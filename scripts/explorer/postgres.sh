# Sourced by job scripts after env.sh and serve.sh: PostgreSQL 17 + pgvector from an
# Apptainer image, with its data directory on node-local /tmp. Sets DSN.
#   start_postgres     initdb, start, create database `agent`; stopped on exit
PGSIF=$ADA_ROOT/pgvector.sif
PGDATA=/tmp/$USER-pg-${SLURM_JOB_ID:-local}
PGPORT=$(( ADA_PORT_BASE + 5 ))
pg() { apptainer exec --bind "/scratch/$USER" "$PGSIF" "$@"; }
stop_postgres() {
  pg pg_ctl -D "$PGDATA" -m fast stop >/dev/null 2>&1 || true
  rm -rf "$PGDATA"
}
start_postgres() {
  pg initdb -D "$PGDATA" -U postgres --auth=trust >/dev/null
  pg pg_ctl -D "$PGDATA" -l "$ADA_ROOT/logs/pg-${SLURM_JOB_ID:-local}.log" -w -o \
    "-p $PGPORT -k /tmp -c listen_addresses=127.0.0.1 -c shared_buffers=2GB -c maintenance_work_mem=4GB -c max_parallel_maintenance_workers=8 -c work_mem=64MB -c huge_pages=off" start
  pg createdb -h 127.0.0.1 -p "$PGPORT" -U postgres agent
  pg postgres --version
  export DSN=postgresql://postgres@127.0.0.1:$PGPORT/agent
}
trap 'stop_postgres; stop_vllms' EXIT
