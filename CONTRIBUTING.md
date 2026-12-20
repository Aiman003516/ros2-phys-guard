# Contributing to ros2-phys-guard

Thank you for helping improve deterministic ROS 2 physical-semantics and unit verification.

## License & Developer Certificate of Origin (DCO)

`ros2-phys-guard` is open-source under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

To ensure clean provenance for all contributors:
1. All commits must include a Developer Certificate of Origin (DCO) sign-off:
   ```bash
   git commit -s -m "fix: ..."
   ```
2. By submitting a Pull Request, your contribution is provided under the standard terms of Apache-2.0 (Section 5 — Submission of Contributions), with no separate contributor license agreement required.

## Local Development & Verification

```bash
pip install -e ".[dev]"
pytest -q
```
