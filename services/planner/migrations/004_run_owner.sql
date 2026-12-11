-- The Planner instance running a confirmed request, so a starting instance interrupts only runs
-- whose instance has stopped (several instances may run at once).
ALTER TABLE requests ADD COLUMN owner_instance text;
