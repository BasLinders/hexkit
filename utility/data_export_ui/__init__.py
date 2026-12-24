"""The Data Export page (pages/data_export.py), one module per part.

- baseline, experiment, sequential, interaction: one module per export mode,
  each rendering its inputs and returning the filled params (experiment also
  builds and runs its shared-scan queries)
- execution: building the SQL, and the pre-execution check, run and export
  for a single query
- _common: checks shared by the modes
"""
