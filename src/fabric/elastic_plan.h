// SPDX-License-Identifier: Apache-2.0
#pragma once

struct ncclProxyConnection;

// One local group submission, spanning all its launch cliques. Scratch
// belongs to each contributing comm's memScoped arena until GroupLeave.
// No reference survives in a kernel argument or a graph host callback.
struct ncclElasticPlan {
  struct Entry {
    Entry *nextPage, *nextAccess;
    const void* queue;
    const void* stream;
    ncclProxyConnection* connection;
    unsigned streams, connections; // Only used on the first entry of a page.
    unsigned requested;
  };
  Entry* pages = nullptr;

  // Each local FIFO queue is unique to a physical page, including its
  // context, proxy, direction and channel. The pointer is an identity,
  // never a read of the progress thread's mutable queue contents.
  template<class Allocate>
  void observe(const void* queue, const void* stream, ncclProxyConnection* connection, Allocate allocate) {
    if (!queue || !connection) return;
    Entry* page = pages;
    while (page && page->queue != queue) page = page->nextPage;
    if (!page) {
      page = allocate();
      *page = {pages, nullptr, queue, stream, connection, 1, 1, 0};
      pages = page;
      return;
    }
    bool newStream = true, newConnection = true;
    for (auto* e = page; e; e = e->nextAccess) {
      if (e->stream == stream) newStream = false;
      if (e->connection == connection) newConnection = false;
      if (!newStream && !newConnection) return;
    }
    // A repeated connection is still ordered by its own head/tail.
    // Distinct connections sharing one launch stream can also queue.
    Entry* e = allocate();
    *e = {nullptr, page->nextAccess, queue, stream, newConnection ? connection : nullptr, 0, 0, 0};
    page->nextAccess = e;
    page->streams += newStream;
    page->connections += newConnection;
  }

  // This is a prefetch upper bound, not a claim that kernels overlapped.
  // A later clique can increase the bound or introduce another connection
  // needing access to the existing capacity. Never wait for growth here.
  template<class Request>
  void prepare(Request request) {
    for (auto* p = pages; p; p = p->nextPage) {
      unsigned width = p->streams < p->connections ? p->streams : p->connections;
      if (width < 2) continue;
      for (auto* e = p; e; e = e->nextAccess) {
        if (e->connection && e->requested < width) {
          request(e->connection, width);
          e->requested = width;
        }
      }
    }
  }
};
