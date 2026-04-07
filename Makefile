#ENGINE ?= docker
DOCKER_ARCH ?= $(shell dpkg --print-architecture 2>/dev/null || uname -m)

ifeq (0, $(shell ls -l /.dockerenv >/dev/null 2>&1 ; echo "$$?"))
  # Already in docker, skip
else ifeq (0, $(shell which docker >/dev/null 2>&1 ; echo "$$?"))
  ENGINE ?= docker
else ifeq (0, $(shell which podman >/dev/null 2>&1 ; echo "$$?"))
  ENGINE ?= podman
else
 $(error "Neither docker or podman in $(PATH), consider installing one")
endif


MOUNT_POINT_DEST ?= /root/BuddelChip
MOUNT_POINT_SRC ?= $(dir $(realpath $(firstword $(MAKEFILE_LIST))))

SC_CONTAINER_IMAGE ?= registry.iti.uni-luebeck.de/buddelchip/buddelchip/systemc
SC_CONTAINER_TAG ?= main

sc_shell: # gives a shell inside the Gemmini container
	$(ENGINE) run $(DOCKER_ARGS) -v $(MOUNT_POINT_SRC):$(MOUNT_POINT_DEST) $(MNT_BASH_RC) \
	 	--security-opt seccomp=unconfined --cap-add=SYS_PTRACE -it \
		$(SC_CONTAINER_IMAGE):$(SC_CONTAINER_TAG) bash

fi_basic_ws:
	$(ENGINE) run $(DOCKER_ARGS) -v $(MOUNT_POINT_SRC):$(MOUNT_POINT_DEST) $(MNT_BASH_RC) \
	 	--security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
		$(SC_CONTAINER_IMAGE):$(SC_CONTAINER_TAG) bash -c "cd $(MOUNT_POINT_DEST)/scripts && python3 inject_basic_ws_data.py"

fi_basic_os:
	$(ENGINE) run $(DOCKER_ARGS) -v $(MOUNT_POINT_SRC):$(MOUNT_POINT_DEST) $(MNT_BASH_RC) \
	 	--security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
		$(SC_CONTAINER_IMAGE):$(SC_CONTAINER_TAG) bash -c "cd $(MOUNT_POINT_DEST)/scripts && python3 inject_basic_os_data.py"