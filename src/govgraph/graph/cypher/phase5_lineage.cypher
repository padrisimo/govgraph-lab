// Phase 5 queries over the operational catalog + lineage graph.
// Format: each query starts with "// name: <id>" followed by an optional "// desc: ..." line.

// name: personal_data_lineage_and_owners
// desc: Acceptance query: which model versions consume personal-data features and who owns the sources?
MATCH (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)
      -[:DERIVED_FROM]->(c:Column)-[:IN]->(d:Dataset)-[:OWNED_BY]->(t:Team)
WHERE f.classification IN ['PERSONAL', 'SPECIAL_CATEGORY']
RETURN m.id AS model_version,
       count(DISTINCT f) AS personal_features,
       collect(DISTINCT f.name) AS features,
       collect(DISTINCT d.name) AS source_datasets,
       collect(DISTINCT t.name) AS source_owners
ORDER BY model_version;

// name: model_feature_lineage
// desc: Full lineage path ModelVersion -> Feature -> Column -> Dataset -> Owner Team.
MATCH path = (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)-[:DERIVED_FROM]->(c:Column)
             -[:IN]->(d:Dataset)-[:OWNED_BY]->(t:Team)
RETURN m.id AS model_version, f.name AS feature, c.id AS column, d.id AS dataset,
       t.name AS owner
ORDER BY feature;

// name: special_category_features_by_model
// desc: Sensitive/special-category features consumed by each model version.
MATCH (m:ModelVersion)-[:USES_FEATURE]->(f:Feature)-[:CLASSIFIED_AS]->(dc:DataClass)
WHERE dc.name = 'SPECIAL_CATEGORY'
RETURN m.id AS model_version, collect(DISTINCT f.name) AS special_category_features
ORDER BY model_version;

// name: dataset_freshness_and_owners
// desc: Dataset freshness (latest event timestamp), row count and owning team.
MATCH (d:Dataset)-[:OWNED_BY]->(t:Team)
RETURN d.id AS dataset, d.rowCount AS row_count, d.freshness AS freshness,
       t.name AS owner
ORDER BY dataset;

// name: feature_views_and_ttl
// desc: Feast registry metadata exported as FeatureView nodes.
MATCH (fv:FeatureView)
OPTIONAL MATCH (fv)-[:CONTAINS]->(f:Feature)
RETURN fv.name AS feature_view, fv.ttlDays AS ttl_days, fv.dataset AS dataset,
       count(f) AS features
ORDER BY feature_view;

// name: untraced_features
// desc: Data quality check: features with no DERIVED_FROM column (should be empty).
MATCH (f:Feature)
WHERE NOT (f)-[:DERIVED_FROM]->(:Column)
RETURN f.id AS feature;

// name: model_versions_and_services
// desc: Registered model versions, their MLflow run and Feast feature service.
MATCH (m:ModelVersion)-[:VERSION_OF]->(s:AISystem)
OPTIONAL MATCH (m)-[:OWNED_BY]->(t:Team)
RETURN m.id AS model_version, s.name AS ai_system, m.runId AS run_id,
       m.featureService AS feature_service, t.name AS owner
ORDER BY model_version;
