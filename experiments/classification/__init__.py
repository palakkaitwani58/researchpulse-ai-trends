"""Phase-1 topic-level emerging-topic classification experiment (see PROTOCOL.md, v3).

Run with bytecode writing disabled so that importing src.emergence_scoring never writes
.pyc files into existing project folders:

    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest experiments/classification/tests -p no:cacheprovider
    PYTHONDONTWRITEBYTECODE=1 python -B -m experiments.classification.run
"""
