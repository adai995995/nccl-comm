// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_BUFFER_MANAGER_H_
#define NCCL_FABRIC_BUFFER_MANAGER_H_

#include <stddef.h>
#include <mutex>
#include "buffer_lease.h"

// Only the physical owner registers an extent. Imported views and cached
// registrations never register a second copy of the backing storage.
enum ncclBufferKind {
  ncclBufferNetRecv, ncclBufferNetSend, ncclBufferNetSharedRecv, ncclBufferNetSharedSend,
  ncclBufferP2pRecv, ncclBufferP2pSend, ncclBufferP2pHeader, ncclBufferPhysical, ncclBufferKindCount
};
enum { ncclBufferProtocolCount = 3, ncclBufferControl = ncclBufferProtocolCount };

struct ncclBufferManager;
struct ncclBufferRequest {
  ncclBufferRecord* record;
  int protocol;
  size_t sliceIndex;

  ncclBufferRequest(ncclBufferRecord* r = nullptr, int p = 0, size_t i = 0) : record(r), protocol(p), sliceIndex(i) {}
};
struct ncclBufferStats {
  uint64_t registered, unregistered, residentBytes, peakBytes;
  uint64_t active, activeBytes, issued, canceled, released, abandoned, errors;
  uint64_t peakActiveBytes, byKind[ncclBufferKindCount], ranges[ncclBufferProtocolCount + 1];
};
struct ncclBufferInfo {
  uint64_t id;
  ncclBufferKind kind;
  int channel, peer, index, netDev;
  size_t bytes, offset, length;
  uint64_t commHash, opCount;
  bool active;
};

// Page ownership follows the CUDA context. Progress, requests and private
// registrations remain local to each connector.
struct ncclContextPages {
  ncclBufferManager* manager = nullptr;
  std::mutex mutex;
  struct p2pCuMemProxyInfo* p2pHeaders = nullptr;
  struct ncclBufferArena* arenas = nullptr;
  struct ncclNetFifoPage* netPages = nullptr;
};
ncclContextPages* ncclBufferPages(ncclBufferManager* manager);
void ncclNetPoolDestroy(ncclBufferManager* manager);
ncclBufferManager* ncclBufferManagerCreate(int device, bool track = true);
void ncclBufferManagerDestroy(ncclBufferManager*& manager);

// Preparation and teardown are serialized with respect to users of this
// allocation. Setup may run concurrently for unrelated allocations.
ncclBufferRecord* ncclBufferRegister(ncclBufferManager*, const void* base, size_t bytes,
                                     ncclBufferKind, int channel, int peer, int index, int netDev,
                                     const void* connection = nullptr);
void ncclBufferEndpoint(ncclBufferRecord*, int channel, int peer, int index);
bool ncclBufferRange(ncclBufferRecord*, int protocol, const void* ptr, size_t bytes);
// Partition a prepared protocol range before publishing its bindings. All
// slices share the physical allocation ID and have independent use rights.
bool ncclBufferSplitRange(ncclBufferRecord*, int protocol, size_t sliceBytes);
void ncclBufferUnregister(ncclBufferRecord*& record);
uint64_t ncclBufferConnectionId(ncclBufferManager*, const void* connection);

// Each allocation has one serialized owner. No allocation, logging, driver calls
// or context lock in the progress path. Caller supplies empty output leases.
// The transport decides when a post can be canceled or safely retired.
// TryAcquire and Describe refer to slice zero when a range has been split.
bool ncclBufferTryAcquire(ncclBufferRecord*, int protocol, uint64_t commHash, uint64_t opCount,
                          ncclBufferLease* out);
bool ncclBufferTryAcquireBatch(const ncclBufferRequest*, size_t n, uint64_t commHash, uint64_t opCount,
                               ncclBufferLease* out);
bool ncclBufferCancel(ncclBufferLease*);
bool ncclBufferRelease(ncclBufferLease*);
// An observation failure must be visible even without a separate event trace.
void ncclBufferRecordError(ncclBufferManager*);

// Inspect active ownership only on the owning thread or after draining it.
bool ncclBufferDescribe(ncclBufferRecord*, int protocol, ncclBufferInfo* out);
bool ncclBufferDescribeSlice(ncclBufferRecord*, int protocol, size_t sliceIndex, ncclBufferInfo* out);
ncclBufferStats ncclBufferSummary(ncclBufferManager*);
#endif
