"""Apply database schema through Alembic migrations."""
from alembic import command
from alembic.config import Config


def initialize_database() -> None:
    command.upgrade(Config("alembic.ini"), "head")
    print("Database migrations applied successfully.")


if __name__ == "__main__":
    initialize_database()
