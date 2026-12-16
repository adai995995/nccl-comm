# SPDX-License-Identifier: Apache-2.0
# Make does not track compiler flags. Both options change layouts shared by
# host and device objects. Keep one stamp per object directory for submakes.
DEVICE_CONFIG := $(OBJDIR)/.device-config
DEVICE_LAYOUT := credits=$(P2P_CREDITS) trace=$(if $(filter 1,$(BUFFER_PLAN_TRACE)),1,0)
.PHONY: check-device-config
$(DEVICE_CONFIG): check-device-config
	@mkdir -p $(dir $@)
	@echo "$(DEVICE_LAYOUT)" | cmp -s - $@ || echo "$(DEVICE_LAYOUT)" > $@
