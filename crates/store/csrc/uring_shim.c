// Tiny ABI-safe C shim over liburing so Rust never has to mirror struct
// io_uring / io_uring_sqe layouts from the kernel headers.
#include <liburing.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    struct io_uring ring;
} nchk_ring_t;

nchk_ring_t *nchk_uring_new(unsigned entries) {
    if (entries == 0) entries = 1;
    nchk_ring_t *r = (nchk_ring_t *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    int rc = io_uring_queue_init(entries, &r->ring, 0);
    if (rc < 0) {
        free(r);
        errno = -rc;
        return NULL;
    }
    return r;
}

void nchk_uring_free(nchk_ring_t *r) {
    if (!r) return;
    (void)io_uring_unregister_buffers(&r->ring);
    io_uring_queue_exit(&r->ring);
    free(r);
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
    for (unsigned i = 0; i < n; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (!sqe) {
            int rc = io_uring_submit(&r->ring);
            if (rc < 0) return rc;
            sqe = io_uring_get_sqe(&r->ring);
            if (!sqe) return (int)submitted;
        }
        io_uring_prep_read_fixed(sqe, fd, (void *)(uintptr_t)addrs[i],
                                 (unsigned)lens[i], offsets[i], buf_indices[i]);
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
    for (unsigned i = 0; i < n; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        if (!sqe) {
            int rc = io_uring_submit(&r->ring);
            if (rc < 0) return rc;
            sqe = io_uring_get_sqe(&r->ring);
            if (!sqe) return (int)submitted;
        }
        io_uring_prep_read(sqe, fd, (void *)(uintptr_t)addrs[i],
                           (unsigned)lens[i], offsets[i]);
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
