"""
Database models and connection for NeonDB PostgreSQL
"""
import os
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey, event
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, scoped_session
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logger for SQL queries
sql_logger = logging.getLogger('sql_queries')
sql_logger.setLevel(logging.INFO)
sql_logger.propagate = False  # Don't propagate to root logger

# Create logs directory
os.makedirs('logs', exist_ok=True)

# Database setup
DATABASE_URL = os.getenv('DATABASE_URL')
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment variables. Please set it in .env file")

# Check if SQL debugging is enabled
DEBUG_SQL = os.getenv('DEBUG_SQL', 'false').lower() == 'true'

# Create engine
engine = create_engine(
    DATABASE_URL, 
    pool_pre_ping=True, 
    pool_size=10, 
    max_overflow=20,
    echo=False  # We'll use custom logging instead
)

# Configure SQL logging to separate file if enabled
if DEBUG_SQL:
    # SQL log handler (separate file)
    sql_handler = RotatingFileHandler(
        'logs/sql.log',
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    sql_handler.setLevel(logging.INFO)
    sql_handler.setFormatter(logging.Formatter(
        '%(asctime)s [SQL] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    sql_logger.addHandler(sql_handler)
    
    @event.listens_for(engine, "before_cursor_execute")
    def receive_before_cursor_execute(conn, cursor, statement, params, context, executemany):
        sql_logger.info("🔍 Query:")
        sql_logger.info(f"   {statement}")
        if params:
            sql_logger.info(f"   Parameters: {params}")
    
    @event.listens_for(engine, "after_cursor_execute")
    def receive_after_cursor_execute(conn, cursor, statement, params, context, executemany):
        sql_logger.info("   ✅ Completed\n")
    
    # Log to main logger too
    main_logger = logging.getLogger(__name__)
    main_logger.info("🔧 SQL Query Logging ENABLED → logs/sql.log")
else:
    main_logger = logging.getLogger(__name__)
    main_logger.info("🔧 SQL Query Logging DISABLED (set DEBUG_SQL=true to enable)")

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
# Create thread-safe scoped session registry
db_session = scoped_session(SessionLocal)
Base = declarative_base()


class User(Base):
    """User model for authentication"""
    __tablename__ = 'users'
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    transactions = relationship("Transaction", back_populates="user")
    upload_sessions = relationship("UploadSession", back_populates="user")
    user_profile = relationship("UserProfile", back_populates="user", uselist=False)


class Transaction(Base):
    """Transaction model"""
    __tablename__ = 'transactions'
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=False)
    upload_session_id = Column(String(100), ForeignKey('upload_sessions.session_id'))
    
    # Transaction details
    date = Column(DateTime, nullable=False)
    narration = Column(Text, nullable=False)
    amount = Column(Float, nullable=False)
    transaction_type = Column(String(20))  # Debit/Credit
    chq_ref_no = Column(String(100))
    value_date = Column(DateTime)
    balance = Column(Float)
    
    # ML predictions
    predicted_category = Column(String(100))
    confidence = Column(Float)
    category_source = Column(String(20))  # 'user' or 'model'
    user_confirmed_category = Column(String(100))  # Category confirmed by user
    is_confirmed = Column(Boolean, default=False)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    user = relationship("User", back_populates="transactions")
    upload_session = relationship("UploadSession", back_populates="transactions")


class UploadSession(Base):
    """Upload session tracking"""
    __tablename__ = 'upload_sessions'
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=False)
    
    filename = Column(String(255))
    total_transactions = Column(Integer)
    labeled_count = Column(Integer, default=0)
    status = Column(String(50))  # 'uploaded', 'labeled', 'trained', 'completed'
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    user = relationship("User", back_populates="upload_sessions")
    transactions = relationship("Transaction", back_populates="upload_session")


class UserProfile(Base):
    """User spending profile for personalized predictions"""
    __tablename__ = 'user_profiles'
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id'), unique=True, nullable=False)
    
    # Spending patterns (JSON stored as text)
    avg_spending_per_category = Column(Text)  # JSON string
    transaction_frequency = Column(Text)  # JSON string
    common_merchants = Column(Text)  # JSON string
    
    # Model performance
    model_accuracy = Column(Float)
    last_trained = Column(DateTime)
    total_confirmations = Column(Integer, default=0)
    
    # User preferences
    min_confidence_threshold = Column(Float, default=0.65)  # Confidence threshold for predictions
    auto_categorize = Column(Boolean, default=True)  # Auto-apply high confidence predictions
    show_explicit_content = Column(Boolean, default=True)  # Show all transaction details
    currency = Column(String(10), default='INR')  # Preferred currency
    language = Column(String(10), default='en')  # Preferred language
    theme = Column(String(20), default='dark')  # UI theme preference
    email_notifications = Column(Boolean, default=True)  # Email notification preference
    weekly_report = Column(Boolean, default=False)  # Weekly spending report
    budget_alerts = Column(Boolean, default=True)  # Budget threshold alerts
    
    # Display preferences
    default_view = Column(String(50), default='dashboard')  # Default landing page
    items_per_page = Column(Integer, default=25)  # Pagination preference
    date_format = Column(String(20), default='DD/MM/YYYY')  # Date display format
    
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    user = relationship("User", back_populates="user_profile")


class Category(Base):
    """Transaction categories"""
    __tablename__ = 'categories'
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False)
    keywords = Column(Text)  # Comma-separated keywords
    icon = Column(String(50))
    color = Column(String(20))
    is_active = Column(Boolean, default=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)


class AppLog(Base):
    """Application logs"""
    __tablename__ = 'app_logs'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    level = Column(String(20), nullable=False, index=True)
    logger_name = Column(String(100))
    message = Column(Text, nullable=False)
    module = Column(String(100))
    func_name = Column(String(100))
    line_no = Column(Integer)
    exception = Column(Text)


def init_db():
    """Initialize database tables"""
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")


def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == "__main__":
    init_db()

