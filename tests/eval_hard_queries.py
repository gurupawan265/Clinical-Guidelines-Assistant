"""
Hard Clinical Retrieval Evaluation Dataset (Phase 2.4 - Step 4).

This module defines 12 curated, challenging clinical retrieval queries designed to
stress-test dense, sparse (BM25), and hybrid RRF retrieval architectures.

Retrieval Challenges Covered:
1. Medical Abbreviations (acronyms vs expanded clinical concepts)
2. Synonyms & Nomenclature Shift (traditional vs updated diagnostic taxonomy, layman vs clinical)
3. Numerical Thresholds (exact cutoffs, laboratory values, and diagnostic metrics)
4. Multi-Concept Queries (complex intersections of symptoms, temporal bounds, and drug classes)
5. Closely Related / Confusable Conditions (etiological & syndromic distinctions between lookalike diseases)
6. Exact Clinical Terminology & Pharmacology (specialized pharmacological agents and microbiological targets)

All expected source IDs and chunk IDs are verified against the canonical 257 section-aware
chunks in the Clinical Guidelines Assistant corpus (SHA-256 fingerprint verified).
"""

from typing import List, Dict, Any, Optional


HARD_CLINICAL_EVAL_QUERIES: List[Dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # 1. Medical Abbreviations (2 queries)
    # -------------------------------------------------------------------------
    {
        "id": "hard_q01",
        "query": "What is a transient ischemic attack or TIA and how does its recovery duration distinguish it from a full stroke?",
        "category": "medical_abbreviations",
        "challenge_type": "Acronym vs clinical concept & duration distinction",
        "expected_source_id": "medlineplus_stroke",
        "expected_chunk_ids": [
            "medlineplus_stroke_chunk_001_0f091149",
        ],
        "target_section": "Stroke > Summary > What is a stroke?",
        "key_evidence": (
            "Another condition that's similar to a stroke is a transient ischemic attack (TIA). "
            "It's sometimes called a 'mini-stroke.' TIAs happen when the blood supply to the brain "
            "is blocked for a short time. The damage to the brain cells isn't permanent, but having "
            "a TIA puts you at much higher risk of having a stroke."
        ),
        "difficulty_explanation": (
            "Dense models tend to map 'transient ischemic attack' to generic cerebrovascular stroke "
            "overviews because high-level stroke representations dominate vector space. Meanwhile, "
            "sparse BM25 can match secondary risk-factor chunks where 'TIA' appears merely in a bullet "
            "list (e.g. chunk 002). Hybrid fusion is required to retrieve the specific chunk defining "
            "the transient, non-permanent nature of TIA."
        ),
    },
    {
        "id": "hard_q02",
        "query": "What is the difference between PrEP and PEP antiretroviral regimens for preventing HIV infection?",
        "category": "medical_abbreviations",
        "challenge_type": "Dual medical acronyms (PrEP vs PEP) and pre- vs post-exposure timing",
        "expected_source_id": "who_hiv",
        "expected_chunk_ids": [
            "who_hiv_chunk_004_70f60a17",
        ],
        "target_section": "HIV and AIDS > Prevention",
        "key_evidence": (
            "Pre-exposure prophylaxis (PrEP) is an additional prevention option. It is an antiretroviral (ARV) "
            "medication used by HIV-negative people to reduce the risk of HIV acquisition... "
            "When given before possible exposures to HIV it is called pre-exposure prophylaxis (PrEP) and when "
            "given after an exposure it is called post-exposure prophylaxis (PEP)."
        ),
        "difficulty_explanation": (
            "Dense retrievers easily confound prophylaxis (PrEP/PEP) with general antiretroviral therapy (ART) "
            "for established infections, frequently ranking chronic ART treatment chunks above preventive ones. "
            "Sparse keyword retrieval can dilute the distinction across chunks with high ARV frequencies. "
            "The query tests whether the retriever isolates the exact section contrasting pre-exposure "
            "and post-exposure prophylaxis."
        ),
    },

    # -------------------------------------------------------------------------
    # 2. Synonyms & Nomenclature Shift (2 queries)
    # -------------------------------------------------------------------------
    {
        "id": "hard_q03",
        "query": "What is the newly updated medical terminology for nonalcoholic fatty liver disease and metabolic dysfunction-associated steatotic liver disease?",
        "category": "synonyms",
        "challenge_type": "Nomenclature shift (fatty liver disease -> steatotic liver disease / MASLD)",
        "expected_source_id": "medlineplus_fatty_liver_disease",
        "expected_chunk_ids": [
            "medlineplus_fatty_liver_disease_chunk_000_91c7d815",
            "medlineplus_fatty_liver_disease_chunk_004_b26b83f1",
        ],
        "target_section": "Steatotic Liver Disease > Summary > What is steatotic liver disease?",
        "key_evidence": (
            "Steatotic liver disease, formerly called fatty liver disease, happens when too much fat "
            "builds up in your liver... ALD is caused by heavy alcohol use. It used to be called alcoholic "
            "fatty liver disease, or alcoholic steatohepatitis... Fatty Liver Disease (MASLD)."
        ),
        "difficulty_explanation": (
            "Clinical nomenclature transitioned from NAFLD/NASH to Steatotic Liver Disease (SLD) / MASLD. "
            "A query utilizing the legacy layman term ('nonalcoholic fatty liver disease') alongside modern "
            "taxonomy ('steatotic liver disease', 'MASLD') fails on pure BM25 if the document exclusively "
            "uses the new terminology, whereas dense embeddings must accurately bridge semantic equivalence "
            "across the nomenclature boundary without drifting to unrelated hepatitis topics."
        ),
    },
    {
        "id": "hard_q04",
        "query": "How does chronic stomach acid reflux or severe pyrosis lead to esophageal complications such as Barrett's esophagus?",
        "category": "synonyms",
        "challenge_type": "Layman vs formal clinical terms (pyrosis vs heartburn) and mucosal metaplasia",
        "expected_source_id": "niddk_gerd",
        "expected_chunk_ids": [
            "niddk_gerd_chunk_000_ffa4c515",
            "niddk_gerd_chunk_001_baf95bec",
        ],
        "target_section": "Acid Reflux (GER & GERD) in Adults > Definition & Facts",
        "key_evidence": (
            "Gastroesophageal reflux (GER) happens when your stomach contents come back up into your esophagus. "
            "Gastroesophageal reflux disease (GERD) is a more severe and long-lasting condition in which GER "
            "causes repeated symptoms or leads to complications over time... heartburn and regurgitation... "
            "Related Conditions: Barrett's Esophagus."
        ),
        "difficulty_explanation": (
            "'Pyrosis' is the formal clinical term for heartburn, but patient-facing clinical guidelines (NIDDK) "
            "use 'heartburn' and 'acid reflux'. BM25 has zero token match for 'pyrosis' in the NIDDK corpus. "
            "Dense models must map 'pyrosis' to gastroesophageal acid regurgitation and retrieve the precise "
            "chunks linking persistent reflux to chronic mucosal complications."
        ),
    },

    # -------------------------------------------------------------------------
    # 3. Numerical Thresholds & Cutoffs (2 queries)
    # -------------------------------------------------------------------------
    {
        "id": "hard_q05",
        "query": "What blood pressure thresholds of 140 mmHg or higher systolic and/or 90 mmHg or higher diastolic measured on two different days diagnose hypertension?",
        "category": "numerical_thresholds",
        "challenge_type": "Exact hemodynamic diagnostic thresholds (systolic ≥140 mmHg and/or diastolic ≥90 mmHg)",
        "expected_source_id": "who_hypertension",
        "expected_chunk_ids": [
            "who_hypertension_chunk_001_7c0d3f6a",
        ],
        "target_section": "Hypertension > Overview",
        "key_evidence": (
            "Hypertension (high blood pressure) is when the pressure in your blood vessels is too high "
            "(140/90 mmHg or higher)... Hypertension is diagnosed if, when it is measured on two different "
            "days, the systolic blood pressure readings on both days is ≥140 mmHg and/or the diastolic "
            "blood pressure readings on both days is ≥90 mmHg."
        ),
        "difficulty_explanation": (
            "Dense embeddings treat numerical values fuzzily; 120/80, 130/80, and 140/90 project to nearly "
            "identical vector representations in general clinical texts, leading dense retrievers to return "
            "complication or prevention passages instead of the diagnostic definition. BM25 matches the "
            "literal numerical tokens '140' and '90' with high precision, demonstrating the essential value "
            "of hybrid fusion."
        ),
    },
    {
        "id": "hard_q06",
        "query": "What specific Body Mass Index BMI cutoffs define adult overweight at 25 and clinical obesity at 30?",
        "category": "numerical_thresholds",
        "challenge_type": "Exact anthropometric cutoffs (BMI >= 25 and BMI >= 30)",
        "expected_source_id": "who_obesity",
        "expected_chunk_ids": [
            "who_obesity_chunk_002_682182b4",
        ],
        "target_section": "Obesity and overweight > Definition of overweight and obesity > Adults",
        "key_evidence": (
            "Adults: overweight is a BMI greater than or equal to 25; and obesity is a BMI greater than or equal to 30. "
            "Children and adolescents aged 5–19 years: overweight is BMI-for-age greater than 1 standard deviation..."
        ),
        "difficulty_explanation": (
            "Over a dozen chunks across 'who_obesity' and 'who_healthy_diet' discuss weight, diet, and obesity risk. "
            "However, only chunk 002 contains the canonical adult diagnostic cutoffs (BMI >= 25 and BMI >= 30). "
            "Dense retrievers often surface epidemiological prevalence chunks or childhood obesity metrics, "
            "requiring the exact numerical anchoring of hybrid retrieval."
        ),
    },

    # -------------------------------------------------------------------------
    # 4. Multi-Concept Queries (2 queries)
    # -------------------------------------------------------------------------
    {
        "id": "hard_q07",
        "query": "What does the MedlinePlus stroke treatment passage state about administering tPA (tissue plasminogen activator) within 4 hours of symptom onset for acute ischemic stroke?",
        "category": "multi_concept",
        "challenge_type": "Multi-entity intersection: acute ischemic stroke + thrombolytic tPA + MedlinePlus passage's 4-hour window statement",
        "expected_source_id": "medlineplus_stroke",
        "expected_chunk_ids": [
            "medlineplus_stroke_chunk_004_0ff9af74",
        ],
        "target_section": "Stroke > Summary > What are the treatments for stroke?",
        "key_evidence": (
            "Acute treatments for ischemic stroke are usually medicines: You may get tPA, (tissue plasminogen "
            "activator), a medicine to dissolve the blood clot. You can only get this medicine within 4 hours "
            "of when your symptoms started. The sooner you can get it, the better your chance of recovery."
        ),
        "difficulty_explanation": (
            "Requires simultaneously resolving four distinct concepts: acute stroke phase, ischemic mechanism, "
            "thrombolytic pharmacology (tPA), and the selected MedlinePlus passage's specific claim of a "
            "4-hour window from symptom onset. Queries with partial concept matches tend to retrieve general "
            "stroke overview or post-stroke rehabilitation chunks unless both dense semantic alignment and "
            "exact keyword matching converge."
        ),
    },
    {
        "id": "hard_q08",
        "query": "What are the recommended daily intake limits for dietary salt under 5 grams and potassium of at least 3510 mg to prevent cardiovascular disease?",
        "category": "multi_concept",
        "challenge_type": "Multi-entity nutritional constraint: sodium restriction (<5g salt / 2g sodium) + potassium target (>=3510 mg)",
        "expected_source_id": "who_healthy_diet",
        "expected_chunk_ids": [
            "who_healthy_diet_chunk_008_c9312092",
        ],
        "target_section": "Healthy diet > WHO guidance on healthy diets > Salt/sodium and potassium",
        "key_evidence": (
            "In adults, salt intake should be limited to less than 5 grams per day (2 grams per day sodium)... "
            "A potassium intake of at least 90 mmol/day (3510 mg/day) for adults may be beneficial... "
            "Lower-sodium salt substitutes (LSSS), in which a proportion of the sodium is typically replaced with potassium..."
        ),
        "difficulty_explanation": (
            "Combines dual electrolyte targets (sodium restriction and potassium sufficiency) with exact clinical "
            "units (grams, milligrams, mmol/day) in the context of cardiovascular prophylaxis. General diet "
            "chunks (carbohydrates, fats, sugars) compete strongly in dense retrieval, while BM25 might match "
            "unrelated hypertension chunks mentioning salt without the specific potassium 3510 mg guidance."
        ),
    },

    # -------------------------------------------------------------------------
    # 5. Closely Related / Confusable Conditions (2 queries)
    # -------------------------------------------------------------------------
    {
        "id": "hard_q09",
        "query": "Which chronic joint disease is an autoimmune condition where the immune system attacks joint tissue in the wrists and fingers rather than mechanical wear and tear?",
        "category": "closely_related_conditions",
        "challenge_type": "Rheumatoid Arthritis (autoimmune/symmetric) vs Osteoarthritis (degenerative/mechanical)",
        "expected_source_id": "medlineplus_rheumatoid_arthritis",
        "expected_chunk_ids": [
            "medlineplus_rheumatoid_arthritis_chunk_001_e8f12cd9",
        ],
        "target_section": "Rheumatoid Arthritis > Summary > What is rheumatoid arthritis?",
        "key_evidence": (
            "Rheumatoid arthritis (RA) is a form of arthritis that causes pain, swelling, and stiffness in your "
            "joints. RA is an autoimmune disease. Although it is most common in the wrist and fingers, this "
            "disease can cause your immune system to attack any joint tissue. The inflammation can also cause "
            "damage to your heart, lungs, eyes, and skin."
        ),
        "difficulty_explanation": (
            "Rheumatoid arthritis (RA) and osteoarthritis (OA) share extensive overlapping vocabulary "
            "('joint pain', 'stiffness', 'swelling', 'cartilage', 'limited movement'). Dense retrievers frequently "
            "confuse OA and RA chunks because their embedding vectors are nearly collinear. The retriever must "
            "discriminate autoimmune etiology and wrist/finger distribution from mechanical wear-and-tear."
        ),
    },
    {
        "id": "hard_q10",
        "query": "Which viral hepatitis infection can be fully cured within 8 to 12 weeks using pan-genotypic direct-acting antivirals DAAs?",
        "category": "closely_related_conditions",
        "challenge_type": "Hepatitis C (curative 8-12 week DAAs) vs Hepatitis B (vaccine prevention & viral suppression)",
        "expected_source_id": "who_hepatitis_c",
        "expected_chunk_ids": [
            "who_hepatitis_c_chunk_011_817eff81",
            "who_hepatitis_c_chunk_003_046fe0cd",
        ],
        "target_section": "Hepatitis C > Testing and diagnosis",
        "key_evidence": (
            "WHO recommends therapy with pan-genotypic direct-acting antivirals (DAAs) for all adults, "
            "adolescents and children down to 3 years of age with chronic hepatitis C infection. "
            "The short-course oral, curative DAA treatment regimens has few if any side-effects. "
            "DAAs can cure most persons with HCV infection, and treatment duration is usually 8 to 12 weeks."
        ),
        "difficulty_explanation": (
            "Hepatitis B and Hepatitis C both infect the liver, produce chronic liver disease, cirrhosis, and cancer, "
            "and are treated with antiviral therapies. However, Hepatitis C is curable in 8-12 weeks with oral DAAs, "
            "whereas Hepatitis B requires lifelong suppression. Dense embeddings often conflate HBV and HCV "
            "treatment passages; the retriever must isolate HCV curative pharmacology."
        ),
    },

    # -------------------------------------------------------------------------
    # 6. Exact Clinical Terminology & Pharmacology (2 queries)
    # -------------------------------------------------------------------------
    {
        "id": "hard_q11",
        "query": "What is the recommended first-line antibiotic treatment of choice in dispersible tablet form for pediatric pneumonia?",
        "category": "exact_clinical_terminology",
        "challenge_type": "Exact pharmacological formulation: amoxicillin dispersible tablets in childhood pneumonia",
        "expected_source_id": "who_pneumonia",
        "expected_chunk_ids": [
            "who_pneumonia_chunk_002_d691fa6a",
        ],
        "target_section": "Pneumonia in children > Treatment",
        "key_evidence": (
            "Pneumonia should be treated with antibiotics. The antibiotic of choice for first line treatment "
            "is amoxicillin dispersible tablets. Most cases of pneumonia require oral antibiotics, which are "
            "often prescribed at a health centre."
        ),
        "difficulty_explanation": (
            "Requires precise retrieval of the specific drug compound and formulation ('amoxicillin dispersible tablets'). "
            "Dense models tend to retrieve general pediatric respiratory infection guidelines or broad pneumonia overview "
            "chunks, whereas BM25 matches the exact pharmacological formulation phrase. Hybrid RRF combines the "
            "pediatric context with exact drug identification."
        ),
    },
    {
        "id": "hard_q12",
        "query": "How is multidrug-resistant tuberculosis MDR-TB specifically defined regarding antimicrobial resistance to rifampicin and isoniazid?",
        "category": "exact_clinical_terminology",
        "challenge_type": "Exact bacteriological definition: MDR-TB dual resistance to rifampicin and isoniazid",
        "expected_source_id": "who_tuberculosis",
        "expected_chunk_ids": [
            "who_tuberculosis_chunk_005_5c3b4d4e",
        ],
        "target_section": "Tuberculosis > Multidrug-resistant TB (MDR-TB)",
        "key_evidence": (
            "Drug resistance emerges when TB medicines are used inappropriately, through incorrect prescription... "
            "MDR-TB is a form of TB caused by bacteria that do not respond to rifampicin and isoniazid, "
            "the two most effective first-line TB medicines."
        ),
        "difficulty_explanation": (
            "Tuberculosis documents contain extensive text on drug regimens, BCG vaccination, and diagnostic testing. "
            "The specific bacteriological definition of MDR-TB requires identifying resistance specifically to both "
            "rifampicin and isoniazid. Dense retrieval alone risks matching broad TB treatment guidelines, while "
            "hybrid fusion rewards the exact dual-drug antimicrobial definition."
        ),
    },
]


def get_hard_queries() -> List[Dict[str, Any]]:
    """Returns the full list of 12 challenging clinical evaluation queries."""
    return list(HARD_CLINICAL_EVAL_QUERIES)


def get_queries_by_category(category: str) -> List[Dict[str, Any]]:
    """Filters hard clinical evaluation queries by specific challenge category."""
    valid_categories = {
        "medical_abbreviations",
        "synonyms",
        "numerical_thresholds",
        "multi_concept",
        "closely_related_conditions",
        "exact_clinical_terminology",
    }
    if category not in valid_categories:
        raise ValueError(f"Unknown category '{category}'. Valid categories: {sorted(valid_categories)}")
    return [q for q in HARD_CLINICAL_EVAL_QUERIES if q["category"] == category]


def _is_non_empty_str(value: Any) -> bool:
    """Returns True when value is a string containing at least one non-whitespace character."""
    return isinstance(value, str) and bool(value.strip())


def verify_dataset_against_index(
    documents: List[Any],
    queries: Optional[List[Dict[str, Any]]] = None,
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """
    Validate dataset integrity and verify every expected chunk and source ID
    against the provided document corpus.

    Rejects:
    1. Empty/non-list query datasets or non-dict entries.
    2. Empty or whitespace-only query IDs, query strings, expected source IDs, or chunk IDs.
    3. Duplicate query IDs across the dataset.
    4. Empty expected_chunk_ids lists.
    5. Duplicate expected chunk IDs within a query.
    6. Missing expected chunks in the index.
    7. Expected chunks whose indexed source_id does not match expected_source_id.
    """
    target_queries = HARD_CLINICAL_EVAL_QUERIES if queries is None else queries
    dataset_errors: List[str] = []
    verification_results: List[Dict[str, Any]] = []

    if not isinstance(target_queries, list) or len(target_queries) == 0:
        msg = "Dataset must be a non-empty list of query entries."
        dataset_errors.append(msg)
        if raise_on_error:
            raise ValueError(f"Hard query dataset validation failed:\n- {msg}")
        return {
            "all_valid": False,
            "total_queries": 0,
            "errors": dataset_errors,
            "results": verification_results,
        }

    chunk_map: Dict[str, Any] = {}
    for doc in documents:
        metadata = getattr(doc, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        cid = metadata.get("chunk_id")
        if _is_non_empty_str(cid):
            chunk_map[cid] = doc

    seen_query_ids: Dict[str, int] = {}
    all_valid = True

    for idx, item in enumerate(target_queries):
        entry_errors: List[str] = []
        if not isinstance(item, dict):
            msg = f"Entry {idx}: query entry must be a dict."
            entry_errors.append(msg)
            dataset_errors.append(msg)
            all_valid = False
            verification_results.append({
                "id": f"<entry_{idx}>",
                "expected_source_id": None,
                "status": "FAIL",
                "errors": entry_errors,
                "details": [],
            })
            continue

        raw_qid = item.get("id")
        if not _is_non_empty_str(raw_qid):
            qid_label = f"<entry_{idx}>"
            entry_errors.append(f"Entry {idx}: query 'id' must be a non-empty string.")
        else:
            qid_clean = raw_qid.strip()
            qid_label = raw_qid
            if qid_clean in seen_query_ids:
                entry_errors.append(
                    f"Query '{qid_clean}': duplicate query ID (first seen at entry {seen_query_ids[qid_clean]})."
                )
            else:
                seen_query_ids[qid_clean] = idx

        query_text = item.get("query")
        if not _is_non_empty_str(query_text):
            entry_errors.append(f"Query '{qid_label}': 'query' must be a non-empty string.")

        exp_src = item.get("expected_source_id")
        has_valid_src = _is_non_empty_str(exp_src)
        if not has_valid_src:
            entry_errors.append(
                f"Query '{qid_label}': 'expected_source_id' must be a non-empty string."
            )

        exp_chunks = item.get("expected_chunk_ids")
        chunks_found: List[Dict[str, Any]] = []

        if not isinstance(exp_chunks, list) or len(exp_chunks) == 0:
            entry_errors.append(
                f"Query '{qid_label}': 'expected_chunk_ids' must be a non-empty list."
            )
        else:
            seen_chunk_ids: set[str] = set()
            for chunk_idx, cid in enumerate(exp_chunks):
                if not _is_non_empty_str(cid):
                    entry_errors.append(
                        f"Query '{qid_label}': expected_chunk_ids[{chunk_idx}] must be a non-empty string."
                    )
                    chunks_found.append({"chunk_id": cid, "found": False, "source_match": False})
                    continue

                cid_clean = cid.strip()
                if cid_clean in seen_chunk_ids:
                    entry_errors.append(
                        f"Query '{qid_label}': duplicate expected chunk ID '{cid}'."
                    )
                    chunks_found.append({
                        "chunk_id": cid,
                        "found": cid in chunk_map,
                        "source_match": False,
                        "duplicate": True,
                    })
                    continue
                seen_chunk_ids.add(cid_clean)

                if cid not in chunk_map:
                    entry_errors.append(
                        f"Query '{qid_label}': expected chunk ID '{cid}' not found in index."
                    )
                    chunks_found.append({"chunk_id": cid, "found": False, "source_match": False})
                    continue

                actual_src = chunk_map[cid].metadata.get("source_id")
                src_match = has_valid_src and (actual_src == exp_src)
                if has_valid_src and not src_match:
                    entry_errors.append(
                        f"Query '{qid_label}': expected chunk ID '{cid}' belongs to source "
                        f"'{actual_src}', not declared expected_source_id '{exp_src}'."
                    )
                chunks_found.append({"chunk_id": cid, "found": True, "source_match": src_match})

        if entry_errors:
            all_valid = False
            dataset_errors.extend(entry_errors)

        verification_results.append({
            "id": qid_label,
            "expected_source_id": exp_src,
            "status": "PASS" if not entry_errors else "FAIL",
            "errors": entry_errors,
            "details": chunks_found,
        })

    if raise_on_error and not all_valid:
        raise ValueError("Hard query dataset validation failed:\n- " + "\n- ".join(dataset_errors))

    return {
        "all_valid": all_valid,
        "total_queries": len(target_queries),
        "errors": dataset_errors,
        "results": verification_results,
    }


if __name__ == "__main__":
    import os
    import pickle
    import sys

    print(f"Loaded {len(HARD_CLINICAL_EVAL_QUERIES)} hard clinical evaluation queries.")
    index_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bm25", "bm25_index.pkl")
    if os.path.exists(index_file):
        with open(index_file, "rb") as f:
            idx_data = pickle.load(f)
        docs = idx_data.get("documents", [])
        report = verify_dataset_against_index(docs)
        print(f"Index validation against {len(docs)} documents: all_valid={report['all_valid']}")
        for r in report["results"]:
            print(f"  [{r['id']}] {r['status']} - source: {r['expected_source_id']}")
            for err in r["errors"]:
                print(f"    ERROR: {err}")
        if not report["all_valid"]:
            sys.exit(1)
    else:
        print(f"BM25 index not found at '{index_file}'. Direct index check skipped.")
