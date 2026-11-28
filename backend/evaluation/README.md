# NOVA-Core offline retrieval evaluation

Run from the repository root:

```bash
python backend/evaluate_core_retrieval.py --k 5
```

The benchmark contains original project-authored queries with expected source-document filenames. It measures whether NOVA-Core's built-in keyword retriever finds the intended document.

Reported metrics:
- **Recall@k:** share of queries for which at least one expected document appears in the top k.
- **Mean reciprocal rank:** rewards finding an expected document nearer the top.
- **Top-one accuracy:** share of queries whose first result is an expected document.

This is a retrieval-only benchmark. It does not establish that generated answers are correct, complete, safe, or useful. Review failures manually and expand the benchmark with independently written queries. The report is generated locally and is not committed automatically.
