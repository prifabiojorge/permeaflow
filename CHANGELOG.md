# Changelog

## 0.2.2 (2026-12-29)
- Primary Hummer diffusivity: removed the 50 ps default lag cap.
  The autocorrelation is now integrated to the last sample before the
  first negative crossing, with no cap by default, matching the
  historical recipe demonstrated byte-for-byte in the reference case
  (a 50 ps cap changed the estimated permeability by +156.84%).
  A cap remains available only when explicitly requested through
  `primary_max_lag_ps`, and is recorded in the result.
- Apache License 2.0 applied.

## 0.2.1
- `replay` command: synthetic demo, public-profile reproduction and
  historical-case reconstruction; audit gates P1-P7.
