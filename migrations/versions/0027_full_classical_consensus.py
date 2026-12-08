"""Publish the automatic Hybrid consensus control in its pinned manifest."""
import json
from pathlib import Path
import sqlalchemy as sa
from alembic import op

revision = '0027_full_classical_consensus'
down_revision = '0026_automatic_hybrid_guidance'
branch_labels = None
depends_on = None

def upgrade():
    spec=json.loads((Path(__file__).resolve().parents[1]/'data/casp-hybrid-consensus-0027.json').read_text())
    op.execute(sa.text("UPDATE algorithm_versions SET enabled=false WHERE algorithm_id='casp-hybrid' AND enabled"))
    op.execute(sa.text("INSERT INTO algorithm_versions (id, algorithm_id, version, specification, enabled) VALUES (CAST(:id AS uuid), 'casp-hybrid', 'casp-backbone-v12', CAST(:spec AS jsonb), true) ON CONFLICT (id) DO UPDATE SET enabled=true").bindparams(id='8d145822-d987-4356-a0a1-a494b5b4c12a',spec=json.dumps(spec)))

def downgrade():
    op.execute(sa.text("UPDATE algorithm_versions SET enabled=false WHERE id='8d145822-d987-4356-a0a1-a494b5b4c12a'"))
    op.execute(sa.text("UPDATE algorithm_versions SET enabled=true WHERE id='8750bf82-3d2a-4091-a564-3c290d9d5f55'"))
