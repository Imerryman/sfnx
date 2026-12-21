# Correlated CUDA capture

Use a dedicated diagnostic process and keep uninstrumented throughput controls
separate. The original `make trace` kernel CSV remains the entry point for
`lab.sh trace`. The correlated recorder is a separate CUDA injection library
with an explicit post-READY interval.

Nsight Systems 2025.3.1 can launch a Volta process and start tracing later.
Its interactive session requires launcher and lifecycle integration and its
duration does not provide a hard report byte cap. The bounded recorder uses
the existing CUDA injection entry point and leaves process management to the
caller. Use only one CUPTI collector in the process.

The capture uses CUPTI activity timestamps. The analysis joins clock anchors
to host protocol and resource records, and reports shared work as shared
where an explicit batch membership record is available. Temporal overlap is
shown separately from ownership.
