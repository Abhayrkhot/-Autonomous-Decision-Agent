-- Track each dispatch attempt so a crash after `dispatching` can be reconciled, and let
-- a reviewer settle ambiguous deliveries as `sent` or `not_sent` after checking.
ALTER TABLE actions ADD COLUMN dispatch_started_at timestamptz;
ALTER TABLE actions ADD COLUMN dispatch_attempts integer NOT NULL DEFAULT 0;
ALTER TABLE actions DROP CONSTRAINT actions_status_check;
ALTER TABLE actions ADD CONSTRAINT actions_status_check CHECK (
    status IN ('pending','approved','rejected','dispatching','sent','unknown','not_sent')
);
CREATE INDEX actions_attention ON actions (status, dispatch_started_at)
    WHERE status IN ('dispatching','unknown');
