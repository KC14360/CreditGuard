"""SQLite persistence package for CreditGuard Day 5 API."""

from creditguard.db.database import DatabaseError, get_connection, initialize_database
from creditguard.db.repository import PersistedAssessment, TransactionRepository

__all__ = [
    "DatabaseError",
    "PersistedAssessment",
    "TransactionRepository",
    "get_connection",
    "initialize_database",
]
