-- W3C trace headers captured at submission, so a worker continues the caller's trace.
ALTER TABLE jobs ADD COLUMN trace_context jsonb;
