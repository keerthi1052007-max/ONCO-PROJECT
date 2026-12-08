# OncoPredict V3 Phase 0 — Empirical Scaffold Feasibility Audit

**Audit Date:** 2026-12-08  
**Sources:** `models/drug_metadata.json` (`234` mapped GDSC2 compounds), `data/processed/gdsc2_response.parquet` (`944` matched cell lines from V2 `splits.json`)

---

## 1. Chemical Standardization & Duplicate Discovery

* **Valid SMILES:** `234 / 234` (`100%`)
* **Salt / Multi-Fragment SMILES:** `8` compounds (stripped to largest fragment via `Chem.GetMolFrags`)
* **Unique Non-Isomeric Canonical SMILES (largest fragment):** `230` (meaning **`4` duplicate/synonym/salt-form pairs = `8` drug entries** share identical parent structures):
  1. `Afuresertib` ↔ `GSK2110183B`
  2. `Bleomycin` ↔ `Bleomycin (50 uM)`
  3. `GSK-LSD1` ↔ `GSK-LSD1-2HCl`
  4. `MK-1775` ↔ `Wee1 Inhibitor`
* **Implication for V3:** Grouping by largest-fragment Bemis–Murcko scaffold **automatically keeps all `4` duplicate/synonym pairs in the same partition**, preventing chemical leakage across Cold-Drug splits.
* **Acyclic Compounds (No Ring System):** `3` (`Cisplatin`, `N-acetyl cysteine`, `glutathione`), grouped under `ACYCLIC` (`2,177` observed pairs).

---

## 2. Bemis–Murcko Scaffold Group Distribution

* **Total Unique Scaffold Groups (incl. `ACYCLIC`):** `218`
* **Singleton Scaffolds (`1` drug):** `205`
* **Multi-Drug Scaffolds (`2–3` drugs):** `13` (maximum group size = `3` drugs)
* **Total Observed `(cell_line, drug)` Pairs (`944` cell lines × `234` mapped drugs):** `192,904`

---

## 3. Empirical 4-Way Greedy Scaffold Split Feasibility (`60% / 12.5% / 12.5% / 15%` Target)

| Partition | Scaffolds | Drugs (% of 234) | Target % | Observed Pairs (% of 192,904) |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | `125` | `141` (`60.26%`) | `60.0%` | `122,242` (`63.37%`) |
| **Validation** | `29` | `29` (`12.39%`) | `12.5%` | `21,764` (`11.28%`) |
| **Calibration** | `29` | `29` (`12.39%`) | `12.5%` | `21,721` (`11.26%`) |
| **Test** | `35` | `35` (`14.96%`) | `15.0%` | `27,177` (`14.09%`) |

* **Conclusion:** **FEASIBLE (PASS).** Because `205 / 218` scaffolds are singletons and the largest scaffold has only `3` drugs, a 4-way scaffold-disjoint split achieves `±0.26%` balance in drug counts and `±3.37%` in observed pairs, yielding **`35` independent test scaffolds (`27,177` test pairs)** for Benchmark 2.
