# SPDX-License-Identifier: Apache-2.0
# Use the same private header configuration as the static library.
.PHONY: test-comm-registry
test-comm-registry: $(LIBDIR)/$(STATICLIBTARGET)
	mkdir -p $(BINDIR)
	$(CXX) -I. -I$(INCDIR) -I$(OBJDIR)/include -Iinclude -I$(INCPLUGIN) $(CXXFLAGS) -I$(DOCA_HOME)/include \
	    ../tests/device_context/comm_registry_probe.cc ../tests/device_context/test_comm_registry_cuda.cc \
	    $(LIBDIR)/$(STATICLIBTARGET) $(LDFLAGS) -o $(BINDIR)/test_comm_registry_cuda
