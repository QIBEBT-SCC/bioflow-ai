-- One-time migration. Stop all writers first. Run with psql -X -v ON_ERROR_STOP=1.
BEGIN;
SET LOCAL lock_timeout = '10s';
SET LOCAL search_path = public, pg_catalog;
LOCK TABLE workflows, project_workflows, workflow_runs, sample_files, project_file_mappings,
           agent_runs, agent_events, agent_messages IN ACCESS EXCLUSIVE MODE;
-- Preserve old tables, including unlinked graphs. No application reads this schema.
CREATE SCHEMA workflow_archive;
REVOKE ALL ON SCHEMA workflow_archive FROM PUBLIC;
ALTER TABLE project_workflows SET SCHEMA workflow_archive;
ALTER TABLE workflows SET SCHEMA workflow_archive;
-- Frozen archives must not follow future project deletes or block account removal.
ALTER TABLE workflow_archive.project_workflows DROP CONSTRAINT project_workflows_project_id_fkey;
ALTER TABLE workflow_archive.workflows DROP CONSTRAINT workflows_owner_id_fkey;
ALTER TABLE workflow_runs DROP CONSTRAINT workflow_runs_workflow_uid_fkey;

CREATE TABLE project_workflows
(
    uid             uuid PRIMARY KEY,
    project_id      INTEGER NOT NULL REFERENCES projects ON DELETE CASCADE,
    storage_uid     uuid NOT NULL,
    name            VARCHAR NOT NULL,
    description     VARCHAR NOT NULL,
    execution_scope INTEGER NOT NULL,
    workflow        jsonb NOT NULL,
    enabled         BOOLEAN NOT NULL,
    create_time     TIMESTAMP NOT NULL,
    update_time     TIMESTAMP NOT NULL,
    revision        INTEGER NOT NULL,
    CONSTRAINT uq_project_workflow_storage UNIQUE (project_id, storage_uid)
);

CREATE TABLE workflow_templates
(
    uid             uuid PRIMARY KEY,
    owner_id        INTEGER NOT NULL REFERENCES users,
    name            VARCHAR NOT NULL,
    description     VARCHAR NOT NULL,
    execution_scope INTEGER NOT NULL,
    workflow        jsonb NOT NULL,
    create_time     TIMESTAMP NOT NULL
);

CREATE TABLE subgraphs
(
    uid             uuid PRIMARY KEY,
    owner_id        INTEGER NOT NULL REFERENCES users,
    name            VARCHAR NOT NULL,
    description     VARCHAR NOT NULL,
    execution_scope INTEGER NOT NULL,
    workflow        jsonb NOT NULL,
    public          BOOLEAN NOT NULL,
    create_time     TIMESTAMP NOT NULL
);

CREATE INDEX ix_workflow_templates_owner_id ON workflow_templates (owner_id);
CREATE INDEX ix_subgraphs_owner_id ON subgraphs (owner_id);
CREATE INDEX ix_project_workflows_created ON project_workflows (project_id, create_time, uid);
CREATE INDEX ix_workflow_templates_created ON workflow_templates (create_time, uid);
CREATE INDEX ix_subgraphs_created ON subgraphs (create_time, uid);
INSERT INTO subgraphs
SELECT uid, owner_id, name, description, execution_scope, workflow, public, now() AT TIME ZONE 'UTC'
FROM workflow_archive.workflows WHERE wf_type=0;
-- No historical workflow is implicitly published, even if previously flagged public.
CREATE TABLE workflow_archive.uid_map (
    project_id integer, old_uid uuid, new_uid uuid UNIQUE NOT NULL, PRIMARY KEY(project_id, old_uid)
);
-- Include runs with no remaining link, without resurrecting deleted dynamic producers.
WITH pairs AS (
    SELECT project_id, workflow_uid FROM workflow_archive.project_workflows
    UNION
    SELECT project_id, workflow_uid FROM workflow_runs WHERE project_id IS NOT NULL AND workflow_uid IS NOT NULL
)
INSERT INTO workflow_archive.uid_map
SELECT project_id, workflow_uid, gen_random_uuid() FROM pairs;

INSERT INTO project_workflows
SELECT m.new_uid, m.project_id, m.old_uid, w.name, w.description, w.execution_scope, w.workflow,
       coalesce(p.enabled,false), coalesce(p.import_time, now() AT TIME ZONE 'UTC'),
       coalesce(p.import_time, now() AT TIME ZONE 'UTC'), 1
FROM workflow_archive.uid_map m
JOIN workflow_archive.workflows w ON w.uid=m.old_uid
LEFT JOIN workflow_archive.project_workflows p ON p.workflow_uid=m.old_uid AND p.project_id=m.project_id;

CREATE TABLE workflow_archive.detached_runs AS
SELECT uid, workflow_uid FROM workflow_runs WHERE project_id IS NULL AND workflow_uid IS NOT NULL;
UPDATE workflow_runs SET workflow_uid=NULL WHERE project_id IS NULL AND workflow_uid IS NOT NULL;
UPDATE workflow_runs r SET workflow_uid=m.new_uid FROM workflow_archive.uid_map m
WHERE r.project_id=m.project_id AND r.workflow_uid=m.old_uid;
ALTER TABLE workflow_runs ADD FOREIGN KEY (workflow_uid) REFERENCES project_workflows ON DELETE SET NULL;
UPDATE sample_files f SET producer_workflow_uid=m.new_uid
FROM samples s JOIN workflow_archive.uid_map m ON s.project_id=m.project_id
WHERE s.uid=f.sample_uid AND f.producer_workflow_uid=m.old_uid;
UPDATE project_file_mappings f SET producer_workflow_uid=m.new_uid FROM workflow_archive.uid_map m
WHERE f.project_id=m.project_id AND f.producer_workflow_uid=m.old_uid;

-- Only rewrite exact UUID values in structured workflow fields. Never rewrite paths, code or prose.
CREATE FUNCTION pg_temp.remap_workflows(doc jsonb, ids jsonb, is_ref boolean DEFAULT false)
RETURNS jsonb LANGUAGE plpgsql IMMUTABLE STRICT AS $$
BEGIN
    CASE jsonb_typeof(doc)
        WHEN 'object' THEN
            RETURN (SELECT coalesce(jsonb_object_agg(k,pg_temp.remap_workflows(v,ids,
                k IN ('workflow_uid','workflow_uids','changed_workflow_uids') OR
                (k='uid' AND coalesce(doc->>'resource','')='workflow'))),'{}'::jsonb)
                FROM jsonb_each(doc) AS obj(k,v));
        WHEN 'array' THEN
            RETURN (SELECT coalesce(jsonb_agg(pg_temp.remap_workflows(v,ids,is_ref) ORDER BY i),'[]'::jsonb)
                    FROM jsonb_array_elements(doc) WITH ORDINALITY AS arr(v,i));
        WHEN 'string' THEN
            IF is_ref THEN RETURN coalesce(ids->(doc#>>'{}'),doc); END IF;
        ELSE NULL;
    END CASE;
    RETURN doc;
END $$;
CREATE TEMP TABLE agent_map ON COMMIT DROP AS
SELECT r.uid, m.ids FROM agent_runs r JOIN agent_sessions s ON s.uid=r.session_uid
JOIN (SELECT project_id, jsonb_object_agg(old_uid::text,new_uid) ids
      FROM workflow_archive.uid_map GROUP BY project_id) m ON m.project_id=coalesce(r.project_id,s.project_id);
CREATE UNIQUE INDEX ON agent_map(uid);
UPDATE agent_runs r SET result_payload=pg_temp.remap_workflows(r.result_payload::jsonb,m.ids),
    interrupt_payload=pg_temp.remap_workflows(r.interrupt_payload::jsonb,m.ids)
FROM agent_map m WHERE r.uid=m.uid AND (r.result_payload IS NOT NULL OR r.interrupt_payload IS NOT NULL);
UPDATE agent_events e SET payload=pg_temp.remap_workflows(e.payload::jsonb,m.ids)
FROM agent_map m WHERE e.run_uid=m.uid AND e.payload::text LIKE '%workflow%';
UPDATE agent_messages a SET parts=pg_temp.remap_workflows(a.parts::jsonb,m.ids)
FROM agent_map m WHERE a.run_uid=m.uid AND a.parts::text LIKE '%workflow%';

DO $$
BEGIN
    IF (SELECT count(*) FROM workflow_archive.uid_map) <> (SELECT count(*) FROM project_workflows)
       OR EXISTS (SELECT FROM workflow_runs r JOIN project_workflows p ON p.uid=r.workflow_uid
                  WHERE r.project_id IS DISTINCT FROM p.project_id)
       OR EXISTS (SELECT FROM workflow_templates) THEN
        RAISE EXCEPTION 'Project workflow integrity check failed';
    END IF;
END $$;
SELECT (SELECT count(*) FROM project_workflows) AS project_graphs,
       (SELECT count(*) FROM subgraphs) AS subgraphs,
       (SELECT count(*) FROM workflow_archive.detached_runs) AS detached_runs,
       (SELECT count(*) FROM workflow_archive.workflows w WHERE w.wf_type<>0 AND NOT EXISTS
           (SELECT FROM workflow_archive.uid_map m WHERE m.old_uid=w.uid)) AS archived_only;
COMMIT;
