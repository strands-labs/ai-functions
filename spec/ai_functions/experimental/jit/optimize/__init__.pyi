"""``jit optimize``, the outer loop, which places a JIT folder's gates and revises them from recorded runs.

``conversations`` reads a run's steps from its record and finds those a gates file's gates decide,
``coverage`` measures what a gates file would cover of the LLM's work, ``stats`` gathers the evidence
about each gate that an agent revising them reads, and ``backfill`` labels a new or changed gate's
first rows from the recorded runs.
"""
