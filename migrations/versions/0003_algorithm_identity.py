"""Keep each registered implementation's provenance immutable."""

from alembic import op

revision = "0003_algorithm_identity"
down_revision = "0002_contracts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE FUNCTION enforce_algorithm_version_identity() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
          IF ROW(NEW.id, NEW.algorithm_id, NEW.version, NEW.specification)
             IS DISTINCT FROM
             ROW(OLD.id, OLD.algorithm_id, OLD.version, OLD.specification)
          THEN
            RAISE EXCEPTION 'Algorithm version identity is immutable' USING ERRCODE = '23514';
          END IF;
          RETURN NEW;
        END;
        $$;
        """
    )
    op.execute(
        "CREATE TRIGGER algorithm_version_identity_immutable BEFORE UPDATE ON algorithm_versions "
        "FOR EACH ROW EXECUTE FUNCTION enforce_algorithm_version_identity()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER algorithm_version_identity_immutable ON algorithm_versions")
    op.execute("DROP FUNCTION enforce_algorithm_version_identity()")
