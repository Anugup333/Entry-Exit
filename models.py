# models.py
from sqlalchemy import Column, Integer, String, create_engine
from sqlalchemy.orm import declarative_base

# SQLite database file
DATABASE_URL = "sqlite:///faces.db"

Base = declarative_base()

class Person(Base):
    __tablename__ = "person"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False, unique=True)
    embedding = Column(String, nullable=False)  # stored encrypted (base64 string)

# Create engine
engine = create_engine(DATABASE_URL, echo=False, future=True)

# Ensure tables exist
Base.metadata.create_all(engine)
