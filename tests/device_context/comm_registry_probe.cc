// SPDX-License-Identifier: Apache-2.0
// Test builds only. Do not add to the library's source list.
#include "comm.h"

// The test keeps an initialized communicator alive for the entire call.
extern "C" __attribute__((visibility("default")))
size_t ncclTestCommSnapshot(ncclComm_t anchor, ncclCommSnapshot* rows, size_t capacity) {
  return anchor->context->commRegistry.snapshot(rows, capacity);
}

extern "C" __attribute__((visibility("default")))
size_t ncclTestResourceSnapshot(ncclComm_t anchor, ncclResourceRow* rows, size_t capacity) {
  auto* context = anchor->context;
  return context->resourceRegistry.snapshot(context->commRegistry, rows, capacity);
}
