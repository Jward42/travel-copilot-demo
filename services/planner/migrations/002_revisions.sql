-- A revision receives a new request row. The source request and its confirmed
-- facts remain unchanged, while all versions share a root for numbering.
ALTER TABLE requests ADD COLUMN root_request_id text;
UPDATE requests SET root_request_id = request_id;
ALTER TABLE requests ALTER COLUMN root_request_id SET NOT NULL;
ALTER TABLE requests ADD CONSTRAINT requests_root_fkey
    FOREIGN KEY (root_request_id) REFERENCES requests (request_id);
ALTER TABLE requests ADD COLUMN parent_plan_version_id text
    REFERENCES plan_versions (plan_version_id);
CREATE INDEX requests_root_request_id_idx ON requests (root_request_id);
