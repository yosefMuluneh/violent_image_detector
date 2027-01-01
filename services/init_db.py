from services.database import Base, get_engine
from services.models import VideoJob  # Registers the model metadata.


def initialize_database() -> None:
    Base.metadata.create_all(bind=get_engine())
    print("Database tables initialized successfully.")


if __name__ == "__main__":
    initialize_database()
