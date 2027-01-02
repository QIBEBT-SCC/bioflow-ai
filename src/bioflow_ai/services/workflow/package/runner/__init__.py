"""Portable Python execution of embedded workflow bundles."""

# Standalone exports carry the same module directly inside runner/.
if __name__.startswith('bioflow_ai.'):
    from bioflow_ai.services.workflow import branch_semantics as branch_semantics
