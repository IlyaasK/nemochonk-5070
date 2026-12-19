// Tiny ABI-safe C shim over liburing so Rust never has to mirror struct
// io_uring / io_uring_sqe layouts from the kernel headers.
#include <liburing.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    struct io_uring ring;
    int file_registered;
} nchk_ring_t;

nchk_ring_t *nchk_uring_new(unsigned entries) {
    if (entries == 0) entries = 1;
    nchk_ring_t *r = (nchk_ring_t *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    struct io_uring_params p = {0};
    int rc = -EINVAL;
    // Engine/Store are Send and may be locked from HTTP worker threads in
    // `nemochonk serve` (different from the thread that ran prewarm_store).
    // Do NOT set IORING_SETUP_SINGLE_ISSUER / IORING_SETUP_DEFER_TASKRUN here,
    // which return -EEXIST when submitted from a different OS thread.
#ifdef IORING_SETUP_COOP_TASKRUN
    p.flags = IORING_SETUP_COOP_TASKRUN
#ifdef IORING_SETUP_TASKRUN_FLAG
            | IORING_SETUP_TASKRUN_FLAG
#endif
            ;
    rc = io_uring_queue_init_params(entries, &r->ring, &p);
#endif
    if (rc == -EINVAL) {
        rc = io_uring_queue_init(entries, &r->ring, 0);
    }
    if (rc < 0) {
        int e = -rc;
        free(r);
        errno = e;
        return NULL;
    }
    return r;
}

void nchk_uring_free(nchk_ring_t *r) {
    if (!r) return;
    (void)io_uring_unregister_buffers(&r->ring);
    if (r->file_registered) {
        (void)io_uring_unregister_files(&r->ring);
    }
    io_uring_queue_exit(&r->ring);
    free(r);
}

int nchk_uring_register_file(nchk_ring_t *r, int fd) {
    if (!r || fd < 0) return -EINVAL;
    int rc = io_uring_register_files(&r->ring, &fd, 1);
    if (rc == 0) {
        r->file_registered = 1;
    }
    return rc;
}

int nchk_uring_register_buffers(nchk_ring_t *r, const uint64_t *addrs,
                                const uint64_t *lens, unsigned n) {
    if (!r) return -EINVAL;
    if (n == 0) return -EINVAL;
    struct iovec *iov = (struct iovec *)calloc(n, sizeof(*iov));
    if (!iov) return -ENOMEM;
    for (unsigned i = 0; i < n; i++) {
        iov[i].iov_base = (void *)(uintptr_t)addrs[i];
        iov[i].iov_len = (size_t)lens[i];
    }
    int rc = io_uring_register_buffers(&r->ring, iov, n);
    free(iov);
    return rc;
}

int nchk_uring_unregister_buffers(nchk_ring_t *r) {
    if (!r) return -EINVAL;
    return io_uring_unregister_buffers(&r->ring);
}

int nchk_uring_submit_reads_fixed(nchk_ring_t *r, int fd,
                                  const uint64_t *offsets, const uint32_t *lens,
                                  const uint64_t *addrs, const uint32_t *buf_indices,
                                  const uint64_t *user_data, unsigned n) {
    if (!r) return -EINVAL;
    unsigned submitted = 0;
    int use_fd = r->file_registered ? 0 : fd;
    for (unsigned i = 0; i < n; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (!sqe) {
            int rc = io_uring_submit(&r->ring);
            if (rc < 0) return rc;
            sqe = io_uring_get_sqe(&r->ring);
            if (!sqe) return (int)submitted;
        }
        io_uring_prep_read_fixed(sqe, use_fd, (void *)(uintptr_t)addrs[i],
                                 (unsigned)lens[i], offsets[i], buf_indices[i]);
        sqe->flags = r->file_registered ? IOSQE_FIXED_FILE : 0;
        io_uring_sqe_set_data64(sqe, user_data[i]);
        submitted++;
    }
    int rc = io_uring_submit(&r->ring);
    if (rc < 0) return rc;
    return (int)submitted;
}


int nchk_uring_submit_reads_plain(nchk_ring_t *r, int fd,
                                  const uint64_t *offsets, const uint32_t *lens,
                                  const uint64_t *addrs,
                                  const uint64_t *user_data, unsigned n) {
    if (!r) return -EINVAL;
    unsigned submitted = 0;
    int use_fd = r->file_registered ? 0 : fd;
    for (unsigned i = 0; i < n; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (!sqe) {
            int rc = io_uring_submit(&r->ring);
            if (rc < 0) return rc;
            sqe = io_uring_get_sqe(&r->ring);
            if (!sqe) return (int)submitted;
        }
        io_uring_prep_read(sqe, use_fd, (void *)(uintptr_t)addrs[i],
                           (unsigned)lens[i], offsets[i]);
        sqe->flags = r->file_registered ? IOSQE_FIXED_FILE : 0;
        io_uring_sqe_set_data64(sqe, user_data[i]);
        submitted++;
    }
    int rc = io_uring_submit(&r->ring);
    if (rc < 0) return rc;
    return (int)submitted;
}

int nchk_uring_wait_cqe(nchk_ring_t *r, uint64_t *user_data, int32_t *res) {
    if (!r) return -EINVAL;
    struct io_uring_cqe *cqe = NULL;
    int rc = io_uring_wait_cqe(&r->ring, &cqe);
    if (rc < 0) return rc;
    *user_data = cqe->user_data;
    *res = cqe->res;
    io_uring_cqe_seen(&r->ring, cqe);
    return 0;
}

// Returns 1 if a CQE was consumed, 0 if the completion queue is empty, <0 on error.
int nchk_uring_peek_cqe(nchk_ring_t *r, uint64_t *user_data, int32_t *res) {
    if (!r) return -EINVAL;
    struct io_uring_cqe *cqe = NULL;
    int rc = io_uring_peek_cqe(&r->ring, &cqe);
    if (rc < 0) return (rc == -EAGAIN) ? 0 : rc;
    if (!cqe) return 0;
    *user_data = cqe->user_data;
    *res = cqe->res;
    io_uring_cqe_seen(&r->ring, cqe);
    return 1;
}

// Batch-drain up to max_n ready CQEs with one io_uring_cq_advance().
int nchk_uring_drain_cqes(nchk_ring_t *r, uint64_t *out_ud, int32_t *out_res,
                          unsigned max_n) {
    if (!r) return -EINVAL;
#ifdef IORING_SQ_TASKRUN
    // Unlike wait_cqe, the raw CQ iteration below never enters the kernel.
    if (io_uring_cq_ready(&r->ring) == 0 &&
        (__atomic_load_n(r->ring.sq.kflags, __ATOMIC_ACQUIRE) & IORING_SQ_TASKRUN)) {
        int rc = io_uring_get_events(&r->ring);
        if (rc < 0) return rc;
    }
#endif
    unsigned n = 0;
    unsigned head;
    struct io_uring_cqe *cqe;
    io_uring_for_each_cqe(&r->ring, head, cqe) {
        if (n >= max_n) break;
        if (out_ud) out_ud[n] = cqe->user_data;
        if (out_res) out_res[n] = cqe->res;
        n++;
    }
    if (n) io_uring_cq_advance(&r->ring, n);
    return (int)n;
}
