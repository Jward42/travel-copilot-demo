-- Keep terminal failure details after the Redis progress stream expires.
ALTER TABLE requests ADD COLUMN failure_code text;
ALTER TABLE requests ADD COLUMN failure_message text;
