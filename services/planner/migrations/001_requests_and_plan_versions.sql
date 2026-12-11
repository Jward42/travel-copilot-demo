-- Planner-owned relational state. The confirmed request is stored as a versioned
-- JSON payload so the M1 single-destination, single-budget shape is not a
-- database rule.

CREATE TABLE requests (
    request_id text PRIMARY KEY,
    draft jsonb NOT NULL,
    confirmed_request jsonb,
    confirmed_at timestamptz,
    status text NOT NULL CHECK (status IN (
        'awaiting_confirmation', 'planning', 'completed', 'failed', 'interrupted')),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((confirmed_at IS NULL) = (confirmed_request IS NULL))
);

CREATE TABLE plan_versions (
    plan_version_id text PRIMARY KEY,
    request_id text NOT NULL REFERENCES requests (request_id),
    version_number integer NOT NULL CHECK (version_number >= 1),
    execution_mode text NOT NULL,
    -- Evidence is held by reference: the result carries evidence IDs and payload keys, not payloads.
    result jsonb NOT NULL,
    evidence_captured_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (request_id, version_number)
);

CREATE FUNCTION reject_plan_version_update() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'plan versions are immutable; create a new version instead';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER plan_versions_immutable
    BEFORE UPDATE ON plan_versions
    FOR EACH ROW EXECUTE FUNCTION reject_plan_version_update();
