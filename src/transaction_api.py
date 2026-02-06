#!/usr/bin/env python3
"""
Transaction Categorization API using Random Forest
Processes bank statements and predicts transaction categories
"""

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import re
import os
import tempfile
import uuid
from werkzeug.utils import secure_filename
from .routes_auth import auth_bp
from .routes_transactions import transactions_bp
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime

# Configure logging with separate files for app, SQL, and errors
os.makedirs('logs', exist_ok=True)

# Create formatters
detailed_formatter = logging.Formatter(
    '%(asctime)s [%(levelname)s] [%(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
simple_formatter = logging.Formatter(
    '%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# 1. Main application log (INFO and above, excludes SQL)
app_handler = RotatingFileHandler(
    'logs/app.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5
)
app_handler.setLevel(logging.INFO)
app_handler.setFormatter(simple_formatter)
app_handler.addFilter(lambda record: record.name != 'sqlalchemy.engine' and record.levelno < logging.ERROR)

# 2. Error log (ERROR and above only)
error_handler = RotatingFileHandler(
    'logs/errors.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5
)
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(detailed_formatter)

# 3. Console handler (for development)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(simple_formatter)
console_handler.addFilter(lambda record: record.name != 'sqlalchemy.engine')

from .database import SessionLocal, AppLog

logger = logging.getLogger(__name__)

# Database Log Handler
class DBHandler(logging.Handler):
    def emit(self, record):
        try:
            # Skip database logging for SQL queries to prevent infinite recursion
            if record.name == 'sqlalchemy.engine' or record.name == 'sql_queries':
                return
                
            # Create a new session for logging
            session = SessionLocal()
            
            # Format message
            msg = self.format(record)
            
            log_entry = AppLog(
                timestamp=datetime.fromtimestamp(record.created),
                level=record.levelname,
                logger_name=record.name,
                message=msg,
                module=record.module,
                func_name=record.funcName,
                line_no=record.lineno,
                exception=record.exc_text
            )
            
            session.add(log_entry)
            session.commit()
            session.close()
        except Exception:
            self.handleError(record)

# 4. Database handler
db_handler = DBHandler()
db_handler.setLevel(logging.INFO)
db_handler.setFormatter(simple_formatter)
# Add filter to explicitely prevent recursion
db_handler.addFilter(lambda record: record.name not in ['sqlalchemy.engine', 'sql_queries'])

# Update root logger configuration
logging.basicConfig(
    level=logging.INFO,
    handlers=[app_handler, error_handler, console_handler, db_handler]
)
# Note: basicConfig does nothing if handlers are already configured, we need to add it manually if so
logging.getLogger().addHandler(db_handler)

logger.info(f"📝 Application logs: {os.path.abspath('logs/app.log')}")
logger.info(f"📝 Error logs: {os.path.abspath('logs/errors.log')}")
logger.info(f"📝 SQL logs: {os.path.abspath('logs/sql.log')} (when DEBUG_SQL=true)")
logger.info(f"📝 Database logs: enabled in 'app_logs' table")

# Get the parent directory (project root) for templates and static files
import pathlib
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
TEMPLATES_DIR = PROJECT_ROOT / 'templates'
STATIC_DIR = PROJECT_ROOT / 'static'

app = Flask(__name__, 
            template_folder=str(TEMPLATES_DIR),
            static_folder=str(STATIC_DIR))
CORS(app)  # Enable CORS for API requests

# Register blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(transactions_bp)

# Request/Response Logging Middleware
@app.before_request
def log_request():
    logger.info("="*80)
    logger.info(f"📥 INCOMING REQUEST")
    logger.info(f"Method: {request.method}")
    logger.info(f"URL: {request.url}")
    logger.info(f"Path: {request.path}")
    logger.info(f"Remote Address: {request.remote_addr}")
    logger.info(f"Headers: {dict(request.headers)}")
    
    if request.method in ['POST', 'PUT', 'PATCH']:
        try:
            logger.info(f"Request Body: {request.get_json(force=True)}")
        except:
            logger.info(f"Request Body (raw): {request.get_data(as_text=True)}")
    logger.info("="*80)

@app.after_request
def log_response(response):
    logger.info("="*80)
    logger.info(f"📤 OUTGOING RESPONSE")
    logger.info(f"Status: {response.status}")
    logger.info(f"Headers: {dict(response.headers)}")
    try:
        if response.content_type and 'application/json' in response.content_type:
            logger.info(f"Response Body: {response.get_data(as_text=True)}")
    except:
        pass
    logger.info("="*80)
    return response

@app.errorhandler(Exception)
def handle_error(error):
    import traceback
    import sys
    
    logger.error("="*80)
    logger.error(f"❌ EXCEPTION OCCURRED")
    logger.error(f"Exception Type: {type(error).__name__}")
    logger.error(f"Exception Message: {str(error)}")
    logger.error(f"Request URL: {request.url}")
    logger.error(f"Request Method: {request.method}")
    logger.error(f"Request Path: {request.path}")
    logger.error(f"Remote Address: {request.remote_addr}")
    
    # Log user if authenticated
    try:
        from .auth import get_current_user
        user = get_current_user()
        if user:
            logger.error(f"User ID: {user.get('user_id', 'Unknown')}")
            logger.error(f"User Email: {user.get('email', 'Unknown')}")
    except:
        pass
    
    # Log request body for POST/PUT/PATCH
    try:
        if request.method in ['POST', 'PUT', 'PATCH']:
            try:
                body = request.get_json(force=True)
                logger.error(f"Request Body: {body}")
            except:
                logger.error(f"Request Body (raw): {request.get_data(as_text=True)[:500]}")
    except:
        pass
    
    # Full traceback and exception info
    logger.error(f"Full Traceback:")
    logger.error(traceback.format_exc())
    exc_type, exc_value, exc_traceback = sys.exc_info()
    logger.error(f"Exception Info: {exc_type}, {exc_value}")
    logger.error("="*80)
    
    return jsonify({
        'error': str(error),
        'type': type(error).__name__
    }), 500


# Category mapping based on common transaction patterns
CATEGORY_RULES = {
    'Food & Dining': ['swiggy', 'zomato', 'restaurant', 'cafe', 'kitchen', 'food', 'eat', 'dinner', 'lunch', 'breakfast', 'pizza', 'burger', 'biryani'],
    'Shopping': ['amazon', 'flipkart', 'myntra', 'mall', 'store', 'mart', 'shop', 'retail', 'purchase'],
    'Transportation': ['uber', 'ola', 'petrol', 'diesel', 'fuel', 'parking', 'toll', 'metro', 'bus', 'railway', 'irctc'],
    'Utilities': ['electricity', 'water', 'gas', 'internet', 'broadband', 'mobile', 'phone', 'recharge', 'bill'],
    'Entertainment': ['netflix', 'spotify', 'prime', 'movie', 'cinema', 'pvr', 'inox', 'gaming', 'steam'],
    'Healthcare': ['hospital', 'medical', 'pharmacy', 'doctor', 'clinic', 'medicine', 'health', 'diagnostic'],
    'Education': ['school', 'college', 'university', 'course', 'udemy', 'coursera', 'education', 'tuition'],
    'Investment': ['mutual fund', 'sip', 'investment', 'trading', 'stock', 'shares', 'zerodha', 'groww'],
    'Insurance': ['insurance', 'lic', 'policy', 'premium'],
    'ATM': ['atm', 'withdrawal', 'cash'],
    'Transfer': ['upi', 'imps', 'neft', 'rtgs', 'transfer', 'payment'],
    'Salary': ['salary', 'income', 'credit', 'bonus'],
    'EMI/Loan': ['emi', 'loan', 'mortgage', 'repayment'],
    'Rent': ['rent', 'lease', 'landlord'],
    'Others': []
}

class TransactionProcessor:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.label_encoder = LabelEncoder()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.is_trained = False
        
    def parse_bank_statement(self, file_path):
        """Parse uploaded HDFC bank statement file (Excel or CSV)"""
        _, extension = os.path.splitext(file_path)
        extension = extension.lower()

        if extension in {'.xls', '.xlsx'}:
            df = pd.read_excel(file_path, header=None)
        elif extension == '.csv':
            df = pd.read_csv(file_path, header=None)
        else:
            raise ValueError("Unsupported file format. Please upload an Excel or CSV statement.")

        # Find the header row (contains 'Date')
        header_idx = None
        for idx, row in df.iterrows():
            if any('date' in str(cell).lower() for cell in row.values):
                header_idx = idx
                break
        
        if header_idx is None:
            raise ValueError("Could not find transaction headers")
        
        # Set proper headers and extract data
        df.columns = df.iloc[header_idx].values
        df = df.iloc[header_idx + 2:]  # Skip header and separator
        
        # Clean column names
        df.columns = ['Date', 'Narration', 'ChqRefNo', 'ValueDate', 'Withdrawal', 'Deposit', 'Balance']
        
        # Filter valid transactions
        df = df.dropna(subset=['Date'])
        df = df[~df['Date'].astype(str).str.contains('\\*')]
        
        # Convert data types
        df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%y', errors='coerce')
        df['Withdrawal'] = pd.to_numeric(df['Withdrawal'], errors='coerce').fillna(0)
        df['Deposit'] = pd.to_numeric(df['Deposit'], errors='coerce').fillna(0)
        df['Balance'] = pd.to_numeric(df['Balance'], errors='coerce')
        df['Narration'] = df['Narration'].astype(str)
        
        # Add transaction type
        df['Type'] = df.apply(lambda x: 'Debit' if x['Withdrawal'] > 0 else 'Credit', axis=1)
        df['Amount'] = df.apply(lambda x: x['Withdrawal'] if x['Withdrawal'] > 0 else x['Deposit'], axis=1)
        
        return df.dropna(subset=['Date'])
    
    def extract_features(self, transactions):
        """Extract features from transaction data"""
        features = []
        
        for _, row in transactions.iterrows():
            narration = str(row.get('Narration', '')).lower()
            
            # Text features
            text_features = {
                'narration_length': len(narration),
                'word_count': len(narration.split()),
                'has_upi': 1 if 'upi' in narration else 0,
                'has_imps': 1 if 'imps' in narration else 0,
                'has_neft': 1 if 'neft' in narration else 0,
                'has_atm': 1 if 'atm' in narration else 0,
                'is_debit': 1 if str(row.get('Type', '')).lower() == 'debit' else 0,
            }

            # Amount features
            try:
                amount = float(row.get('Amount', 0))
            except (TypeError, ValueError):
                amount = 0.0
            text_features.update({
                'amount': amount,
                'amount_log': np.log1p(amount),
                'is_round_amount': 1 if amount % 100 == 0 else 0,
                'is_small_amount': 1 if amount < 500 else 0,
                'is_large_amount': 1 if amount > 10000 else 0,
            })
            
            # Date features
            date_value = row.get('Date')
            date_features = {
                'day_of_week': np.nan,
                'day_of_month': np.nan,
                'month': np.nan,
                'is_weekend': 0,
                'is_month_end': 0,
            }

            if pd.notna(date_value):
                date_value = pd.to_datetime(date_value, errors='coerce')

            if pd.notna(date_value):
                date_features.update({
                    'day_of_week': date_value.dayofweek,
                    'day_of_month': date_value.day,
                    'month': date_value.month,
                    'is_weekend': 1 if date_value.dayofweek >= 5 else 0,
                    'is_month_end': 1 if date_value.is_month_end else 0,
                })

            text_features.update(date_features)
            
            features.append(text_features)
        
        return pd.DataFrame(features)
    
    def predict_category_rule_based(self, narration):
        """Rule-based category prediction"""
        narration_lower = str(narration).lower()
        
        for category, keywords in CATEGORY_RULES.items():
            if category == 'Others':
                continue
            for keyword in keywords:
                if keyword in narration_lower:
                    return category
        
        return 'Others'
    
    def prepare_training_data(self, transactions, use_rule_based=True):
        """Prepare training data using either rule-based or provided labels"""
        data = transactions.copy()
        if use_rule_based or 'Category' not in data.columns:
            data['Category'] = data['Narration'].apply(self.predict_category_rule_based)
        else:
            data['Category'] = data['Category'].astype(str)
        
        # Extract features
        features = self.extract_features(data)
        
        # Add TF-IDF features
        tfidf_features = self.vectorizer.fit_transform(data['Narration'].astype(str))
        tfidf_df = pd.DataFrame(tfidf_features.toarray(), 
                                columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])])
        
        # Combine features
        X = pd.concat([features.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)
        
        # Encode labels
        y = self.label_encoder.fit_transform(data['Category'])
        
        return X, y, data
    
    def train_model(self, transactions, use_rule_based=True):
        """Train Random Forest model"""
        X, y, transactions_with_categories = self.prepare_training_data(transactions, use_rule_based)
        
        train_score = test_score = 0.0
        trained = False
        
        try:
            if len(np.unique(y)) < 2 or len(y) < 5:
                raise ValueError("Insufficient data for stratified split")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train model
            self.model.fit(X_train, y_train)
            self.is_trained = True
            trained = True
            
            # Calculate accuracy
            train_score = self.model.score(X_train, y_train)
            test_score = self.model.score(X_test, y_test)
        except ValueError:
            # Fallback to training on the entire dataset when split fails
            self.model.fit(X, y)
            self.is_trained = True
            trained = True
            train_score = test_score = self.model.score(X, y)
        
        # Feature importance
        feature_importance = []
        if trained:
            feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)
            feature_importance = feature_importance.to_dict('records')
        
        return {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'top_features': feature_importance,
            'categories_distribution': pd.Series(self.label_encoder.inverse_transform(y)).value_counts().to_dict()
        }
    
    def predict(self, transactions):
        """Predict categories for new transactions"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        # Extract features
        features = self.extract_features(transactions)
        
        # Add TF-IDF features
        tfidf_features = self.vectorizer.transform(transactions['Narration'].astype(str))
        tfidf_df = pd.DataFrame(tfidf_features.toarray(), 
                                columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])])
        
        # Combine features
        X = pd.concat([features.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)
        
        # Predict
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Get categories
        categories = self.label_encoder.inverse_transform(predictions)
        
        # Get confidence scores
        max_probs = probabilities.max(axis=1)
        
        return categories, max_probs

# Initialize processor and in-memory stores
processor = TransactionProcessor()
last_transactions_df = pd.DataFrame()
upload_sessions = {}


@app.route('/api/health')
def health_check():
    """Health check endpoint for load balancers and container orchestration"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '1.0.0'
    }), 200


@app.route('/')
def index():
    """Serve the simple web UI."""
    return render_template('index.html')

@app.route('/login')
def login_page():
    """Serve the login/signup page."""
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    """Serve the dashboard page."""
    return render_template('dashboard.html')

@app.route('/upload')
def upload_page():
    """Serve the upload page."""
    return render_template('index.html')

@app.route('/transactions')
def transactions_page():
    """Serve the transactions page."""
    return render_template('transactions.html')

@app.route('/api/upload', methods=['POST'])
def upload_and_prepare():
    """Upload bank statement (Excel/CSV/PDF) and save transactions to database"""
    from .auth import decode_token
    from .database import SessionLocal, Transaction, UploadSession
    
    global upload_sessions
    try:
        # Get current user from token
        auth_header = request.headers.get('Authorization')
        current_user = None
        if auth_header and auth_header.startswith('Bearer '):
            try:
                token = auth_header.split(' ')[1]
                payload = decode_token(token)
                current_user = {'id': payload['user_id'], 'email': payload['email']}
            except Exception as e:
                logger.warning(f"Failed to decode token: {str(e)}")
        
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get password if provided
        password = request.form.get('password', None)
        
        # Get bank format if provided (for PDF parsing)
        bank_format = request.form.get('bank_format', 'auto')
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        temp_dir = tempfile.mkdtemp(prefix='uploads_')
        filepath = os.path.join(temp_dir, filename)
        file.save(filepath)
        
        _, extension = os.path.splitext(filename)
        extension = extension.lower()
        
        # Check if it's a PDF
        if extension == '.pdf':
            from .pdf_parser import PDFStatementParser
            
            pdf_parser = PDFStatementParser()
            
            # Check if PDF is password protected
            with open(filepath, 'rb') as pdf_file:
                is_protected = pdf_parser.is_password_protected(pdf_file)
                
                if is_protected and not password:
                    # Return special response indicating password needed
                    return jsonify({
                        'status': 'password_required',
                        'message': 'This PDF is password protected. Please provide the password.',
                        'filename': filename
                    }), 401
                
                if is_protected and password:
                    # Verify password
                    pdf_file.seek(0)
                    if not pdf_parser.verify_password(pdf_file, password):
                        return jsonify({
                            'error': 'Incorrect PDF password',
                            'status': 'password_incorrect'
                        }), 401
                
                # Parse PDF with bank format hint
                pdf_file.seek(0)
                try:
                    transactions = pdf_parser.parse_pdf(pdf_file, password, bank_format=bank_format)
                    
                    if transactions is None or transactions.empty:
                        return jsonify({'error': 'No transactions found in the PDF.'}), 400
                    
                except Exception as e:
                    return jsonify({'error': f'Error parsing PDF: {str(e)}'}), 400
        else:
            # Parse Excel/CSV format
            transactions = processor.parse_bank_statement(filepath)
            
        if transactions.empty:
            return jsonify({'error': 'No transactions found in the uploaded statement.'}), 400

        transactions = transactions.reset_index(drop=True)
        transactions['RowID'] = transactions.index.astype(int)

        session_id = str(uuid.uuid4())
        upload_sessions[session_id] = {
            'transactions': transactions
        }

        # Save transactions to database if user is logged in
        if current_user:
            db = SessionLocal()
            try:
                # Create upload session
                upload_session = UploadSession(
                    session_id=session_id,
                    user_id=current_user['id'],
                    filename=filename,
                    total_transactions=len(transactions),
                    labeled_count=0,
                    status='uploaded'
                )
                db.add(upload_session)
                db.flush()
                
                # Save each transaction
                for _, row in transactions.iterrows():
                    # Use rule-based prediction for initial category
                    predicted_category = processor.predict_category_rule_based(row.get('Narration', ''))
                    
                    # Convert date
                    date_value = row.get('Date')
                    if pd.notna(date_value):
                        date_value = pd.to_datetime(date_value, errors='coerce')
                    else:
                        date_value = None
                    
                    transaction = Transaction(
                        user_id=current_user['id'],
                        upload_session_id=session_id,
                        date=date_value,
                        narration=str(row.get('Narration', '')),
                        amount=float(row.get('Amount', 0) or 0),
                        transaction_type=str(row.get('Type', '')),
                        balance=float(row.get('Balance', 0) or 0) if pd.notna(row.get('Balance')) else None,
                        predicted_category=predicted_category,
                        confidence=0.7,  # Rule-based confidence
                        category_source='model',
                        is_confirmed=False
                    )
                    db.add(transaction)
                
                db.commit()
                logger.info(f"✅ Saved {len(transactions)} transactions to database for user {current_user['id']}")
            except Exception as e:
                db.rollback()
                logger.error(f"❌ Failed to save transactions to database: {str(e)}")
                raise
            finally:
                db.close()

        sample_size = min(10, len(transactions))
        sample_df = transactions.sample(sample_size, random_state=42) if sample_size else pd.DataFrame()

        def serialize_transaction(row):
            date_value = row.get('Date')
            if pd.notna(date_value):
                if not isinstance(date_value, str):
                    date_value = pd.to_datetime(date_value, errors='coerce')
                if isinstance(date_value, pd.Timestamp):
                    date_value = date_value.strftime('%Y-%m-%d')
            else:
                date_value = None
            return {
                'row_id': int(row.get('RowID', 0)),
                'Date': date_value,
                'Narration': row.get('Narration', ''),
                'Amount': float(row.get('Amount', 0) or 0),
                'Type': row.get('Type', '')
            }

        response = {
            'status': 'success',  # Changed from 'awaiting_labels' to 'success'
            'upload_id': session_id,
            'total_transactions': int(len(transactions)),
            'sample_transactions': [serialize_transaction(row) for _, row in sample_df.iterrows()],
            'categories': list(CATEGORY_RULES.keys())
        }
        
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

    finally:
        try:
            if 'filepath' in locals() and os.path.exists(filepath):
                os.remove(filepath)
            if 'temp_dir' in locals() and os.path.isdir(temp_dir):
                os.rmdir(temp_dir)
        except OSError:
            pass

@app.route('/api/predict', methods=['POST'])
def predict_transactions():
    """Predict categories for new transactions"""
    try:
        if not processor.is_trained:
            return jsonify({'error': 'Model not trained. Please upload training data first.'}), 400
        
        data = request.json
        if not data or 'transactions' not in data:
            return jsonify({'error': 'No transactions provided'}), 400

        # Convert to DataFrame
        df = pd.DataFrame(data['transactions'])

        if df.empty:
            return jsonify({'error': 'No transactions provided'}), 400

        # Normalize columns (case-insensitive aliases)
        df.columns = [str(col).strip() for col in df.columns]

        def normalize_header(name):
            return re.sub(r'[^a-z0-9]+', '', str(name).lower())

        normalized_to_original = {}
        for col in df.columns:
            normalized_key = normalize_header(col)
            if normalized_key and normalized_key not in normalized_to_original:
                normalized_to_original[normalized_key] = col

        def resolve_column(*aliases):
            for alias in aliases:
                normalized_alias = normalize_header(alias)
                if normalized_alias in normalized_to_original:
                    return normalized_to_original[normalized_alias], alias
            return None, None

        date_source, _ = resolve_column('date', 'transaction_date', 'value_date')
        if date_source:
            df['Date'] = pd.to_datetime(df[date_source], errors='coerce')
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        else:
            df['Date'] = pd.NaT

        amount_source, amount_alias = resolve_column('amount', 'transaction_amount', 'withdrawal', 'deposit', 'credit', 'debit')
        if amount_source:
            df['Amount'] = pd.to_numeric(df[amount_source], errors='coerce').fillna(0)
        elif 'Amount' in df.columns:
            df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)
        else:
            df['Amount'] = 0.0

        type_source, type_alias = resolve_column('type', 'transaction_type', 'credit_debit')
        if type_source:
            df['Type'] = df[type_source].fillna('').astype(str)
        elif 'Type' in df.columns:
            df['Type'] = df['Type'].fillna('').astype(str)
        else:
            df['Type'] = np.where(df['Amount'] >= 0, 'Debit', 'Credit')

        # Adjust inferred type if the amount alias implies the direction
        if not type_source and amount_alias in {'deposit', 'credit'}:
            df['Type'] = 'Credit'
        elif not type_source and amount_alias in {'withdrawal', 'debit'}:
            df['Type'] = 'Debit'

        narration_source, narration_alias = resolve_column('narration', 'description', 'details', 'transaction_details')
        if narration_source and narration_source != 'Narration':
            df['Narration'] = df[narration_source].fillna('').astype(str)
        elif 'Narration' in df.columns:
            df['Narration'] = df['Narration'].fillna('').astype(str)
        else:
            df['Narration'] = ''

        # Predict categories
        categories, confidences = processor.predict(df)
        
        # Prepare response
        results = []
        for i, (cat, conf) in enumerate(zip(categories, confidences)):
            results.append({
                'transaction': data['transactions'][i],
                'predicted_category': cat,
                'confidence': float(conf)
            })
        
        return jsonify({'predictions': results})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/train-feedback', methods=['POST'])
def train_with_feedback():
    """Train the model using user-provided labels and predict remaining transactions"""
    global last_transactions_df, upload_sessions
    try:
        data = request.json or {}
        upload_id = data.get('upload_id')
        labels = data.get('labels', [])
        min_confidence = data.get('min_confidence', 0.65)

        try:
            min_confidence = float(min_confidence)
        except (TypeError, ValueError):
            min_confidence = 0.65
        min_confidence = max(0.0, min(0.99, min_confidence))

        if not upload_id or upload_id not in upload_sessions:
            return jsonify({'error': 'Invalid or expired upload session.'}), 400

        if not labels:
            return jsonify({'error': 'Please provide labeled transactions.'}), 400

        transactions = upload_sessions[upload_id]['transactions'].copy()
        label_map = {}
        valid_categories = set(CATEGORY_RULES.keys())

        for label in labels:
            row_id = label.get('row_id')
            category = label.get('category')
            if row_id is None or category not in valid_categories:
                return jsonify({'error': 'Invalid label payload.'}), 400
            label_map[int(row_id)] = category

        labeled_df = transactions[transactions['RowID'].isin(label_map.keys())].copy()
        if labeled_df.empty:
            return jsonify({'error': 'Row identifiers do not match available transactions.'}), 400

        labeled_df['Category'] = labeled_df['RowID'].map(label_map)

        training_results = processor.train_model(labeled_df, use_rule_based=False)

        # Predict for all transactions
        categories, confidences = processor.predict(transactions)
        transactions['Predicted_Category'] = categories
        transactions['Confidence'] = confidences
        transactions['Category_Source'] = np.where(
            transactions['RowID'].isin(label_map.keys()),
            'user',
            'model'
        )
        transactions.loc[transactions['Category_Source'] == 'user', 'Predicted_Category'] = (
            transactions.loc[transactions['Category_Source'] == 'user', 'RowID'].map(label_map)
        )
        transactions.loc[transactions['Category_Source'] == 'user', 'Confidence'] = 1.0

        # Determine high- vs low-confidence predictions based on configurable threshold
        confidence_series = transactions['Confidence'].astype(float).fillna(0.0)
        high_conf_mask = confidence_series >= min_confidence
        high_conf_count = int(high_conf_mask.sum())
        total_count = int(len(transactions))
        coverage = (high_conf_count / total_count) if total_count > 0 else 0.0

        last_transactions_df = transactions.copy()
        upload_sessions.pop(upload_id, None)

        def format_date(value):
            if pd.isna(value):
                return None
            if isinstance(value, pd.Timestamp):
                return value.strftime('%Y-%m-%d')
            try:
                parsed = pd.to_datetime(value, errors='coerce')
                return parsed.strftime('%Y-%m-%d') if pd.notna(parsed) else None
            except Exception:
                return str(value)

        def serialize_row(row):
            return {
                'row_id': int(row.get('RowID', 0)),
                'Date': format_date(row.get('Date')),
                'Narration': row.get('Narration', ''),
                'Amount': float(row.get('Amount', 0) or 0),
                'Type': row.get('Type', ''),
                'category': row.get('Predicted_Category'),
                'confidence': float(row.get('Confidence', 0) or 0),
                'category_source': row.get('Category_Source'),
                'high_confidence': bool(float(row.get('Confidence', 0) or 0) >= min_confidence)
            }

        high_conf_df = transactions[high_conf_mask].copy()
        low_conf_df = transactions[~high_conf_mask].copy()

        predictions_all = [serialize_row(row) for _, row in transactions.iterrows()]
        high_conf_predictions = [serialize_row(row) for _, row in high_conf_df.iterrows()]
        low_conf_predictions = [serialize_row(row) for _, row in low_conf_df.iterrows()]

        # Spending distribution for pie chart: only use high-confidence debit transactions
        spending_df = high_conf_df.copy()
        spending_df['Type'] = spending_df['Type'].fillna('').astype(str)
        spending_df['SpendingAmount'] = np.where(
            spending_df['Type'].str.lower() == 'debit',
            spending_df['Amount'],
            0
        )
        spending_distribution = spending_df.groupby('Predicted_Category')['SpendingAmount'].sum().to_dict()

        low_conf_spending_df = low_conf_df.copy()
        low_conf_spending_df['Type'] = low_conf_spending_df['Type'].fillna('').astype(str)
        low_conf_spending_df['SpendingAmount'] = np.where(
            low_conf_spending_df['Type'].str.lower() == 'debit',
            low_conf_spending_df['Amount'],
            0
        )
        low_conf_spending_total = float(low_conf_spending_df['SpendingAmount'].sum()) if not low_conf_spending_df.empty else 0.0

        response = {
            'status': 'trained',
            'total_transactions': total_count,
            'training_results': training_results,
            'min_confidence': min_confidence,
            'high_confidence_coverage': coverage,
            'high_confidence_count': high_conf_count,
            'low_confidence_count': total_count - high_conf_count,
            'predictions': predictions_all,
            'high_confidence_predictions': high_conf_predictions,
            'low_confidence_predictions': low_conf_predictions,
            'spending_distribution': spending_distribution,
            'low_conf_spending_total': low_conf_spending_total
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/random-transaction', methods=['GET'])
def get_random_transaction():
    """Return a random transaction from the last uploaded statement."""
    global last_transactions_df
    if last_transactions_df is None or last_transactions_df.empty:
        return jsonify({'error': 'No transactions available. Upload a statement first.'}), 400

    random_row = last_transactions_df.sample(1).iloc[0]

    date_value = random_row.get('Date')
    if pd.notna(date_value):
        if not isinstance(date_value, str):
            date_value = pd.to_datetime(date_value, errors='coerce')
        if isinstance(date_value, pd.Timestamp):
            date_value = date_value.strftime('%Y-%m-%d')
    else:
        date_value = None
    
    transaction = {
        'Date': date_value,
        'Narration': random_row.get('Narration', ''),
        'Amount': float(random_row.get('Amount', 0) or 0),
        'Type': random_row.get('Type', ''),
        'Predicted_Category': (
            random_row.get('Predicted_Category')
            if not pd.isna(random_row.get('Predicted_Category'))
            else None
        ),
        'Confidence': (
            float(random_row.get('Confidence'))
            if 'Confidence' in random_row and not pd.isna(random_row.get('Confidence'))
            else None
        ),
        'Category_Source': random_row.get('Category_Source', 'model')
    }
    return jsonify({'transaction': transaction})

@app.route('/api/categories', methods=['GET'])
def get_categories():
    """Get available categories"""
    return jsonify({'categories': list(CATEGORY_RULES.keys())})

class SMSParser:
    def parse(self, messages):
        import re
        import pandas as pd
        from datetime import datetime
        
        parsed = []
        for msg in messages:
            body = msg.get('body', '')
            date_sent = msg.get('date', 0)
            
            # Skip non-transactional
            if not re.search(r'(debited|credited|spent|paid|received|withdraw|purchase|sent|transfer)', body, re.IGNORECASE):
                continue

            # Extract Amount
            amt_match = re.search(r'(?:Rs\.?|INR)\s*([\d,]+(?:\.\d{2})?)', body, re.IGNORECASE)
            amount = 0.0
            if amt_match:
                try:
                    amount = float(amt_match.group(1).replace(',', ''))
                except: pass
            
            # Date
            dt = datetime.fromtimestamp(int(date_sent)/1000)
            
            # Type
            txn_type = 'Withdrawal'
            if re.search(r'(credited|received|deposit)', body, re.IGNORECASE):
                txn_type = 'Deposit'
            
            parsed.append({
                'Date': dt.strftime('%d-%m-%Y'),
                'Narration': body[:200],
                'Withdrawal': amount if txn_type == 'Withdrawal' else 0,
                'Deposit': amount if txn_type == 'Deposit' else 0,
                'Balance': 0,
                'chq_ref_no': str(date_sent)
            })
            
        return pd.DataFrame(parsed)

@app.route('/api/parse-sms', methods=['POST'])
def parse_sms():
    from .database import SessionLocal, Transaction, UploadSession
    from .auth import decode_token
    from datetime import datetime
    
    try:
        data = request.get_json()
        messages = data.get('messages', [])
        
        parser = SMSParser()
        transactions = parser.parse(messages)
        
        if transactions.empty:
            return jsonify({'message': 'No transactions found in SMS messages.'}), 200

        # Predict categories
        if processor.is_trained:
            categories, confidences = processor.predict(transactions)
            transactions['PredictedCategory'] = categories
            transactions['Confidence'] = confidences
        
        # Save directly to DB
        saved_count = 0
        
        auth_header = request.headers.get('Authorization')
        user_id = None
        if auth_header and auth_header.startswith('Bearer '):
            try:
                token = auth_header.split(' ', 1)[1]
                payload = decode_token(token)
                user_id = payload['user_id']
            except Exception:
                pass
            
        if user_id:
            db = SessionLocal()
            try:
                for _, row in transactions.iterrows():
                    # Dedup check
                    exists = db.query(Transaction).filter(
                        Transaction.user_id == user_id,
                        Transaction.chq_ref_no == row['chq_ref_no']
                    ).first()
                    if exists: continue

                    amt = float(row['Withdrawal']) if row['Withdrawal'] > 0 else float(row['Deposit'])
                    typ = 'Debit' if row['Withdrawal'] > 0 else 'Credit'

                    # Skip transactions with zero amount
                    if amt == 0:
                        continue
                    
                    txn = Transaction(
                        user_id=user_id,
                        date=datetime.strptime(row['Date'], '%d-%m-%Y'),
                        narration=row['Narration'],
                        amount=amt,
                        transaction_type=typ,
                        user_confirmed_category=row.get('PredictedCategory', 'Uncategorized'),
                        is_confirmed=False, 
                        category_source='sms_parser',
                        chq_ref_no=row['chq_ref_no']
                    )
                    db.add(txn)
                    saved_count += 1
                db.commit()
            except Exception as e:
                logger.error(f"Error saving SMS: {e}")
            finally:
                db.close()
                
        return jsonify({'message': f'Successfully parsed and saved {saved_count} transactions.'}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/me', methods=['GET'])
def get_user_profile():
    """Get current user profile (alias for /api/auth/me for mobile app)"""
    from .database import SessionLocal, User, UserProfile
    from .auth import decode_token
    
    db = SessionLocal()
    try:
        auth_header = request.headers.get('Authorization')
        if not auth_header or not auth_header.startswith('Bearer '):
             return jsonify({'error': 'Missing or malformed token'}), 401

        token = auth_header.split(' ', 1)[1]
        payload = decode_token(token)
        user_id = payload['user_id']
        
        user_obj = db.query(User).filter(User.id == user_id).first()
        
        if not user_obj:
            return jsonify({'error': 'User not found'}), 404
        
        profile = db.query(UserProfile).filter(UserProfile.user_id == user_obj.id).first()
        
        return jsonify({
            'user': {
                'id': user_obj.id,
                'email': user_obj.email,
                'username': user_obj.username,
                'created_at': user_obj.created_at.isoformat(),
                'profile': {
                    'min_confidence_threshold': profile.min_confidence_threshold if profile else 0.65,
                    'auto_categorize': profile.auto_categorize if profile else True,
                    'currency': profile.currency if profile else 'INR',
                    'theme': profile.theme if profile else 'dark'
                }
            }
        }), 200
        
    except Exception as e:
        logger.error(f"Error fetching user profile: {str(e)}")
        return jsonify({'error': f'Failed to fetch user info: {str(e)}'}), 500
        
    finally:
        db.close()


if __name__ == '__main__':
    # Train on the provided file initially
    sample_file = '/mnt/user-data/uploads/Acct_Statement_8806_09112025_13_37_48.xls'
    if os.path.exists(sample_file):
        print("Loading and training on sample data...")
        transactions = processor.parse_bank_statement(sample_file)
        training_results = processor.train_model(transactions)
        categories, confidences = processor.predict(transactions)
        transactions['Predicted_Category'] = categories
        transactions['Confidence'] = confidences
        last_transactions_df = transactions.copy()
        print(f"Model trained! Accuracy: {training_results['test_accuracy']:.2%}")
    
    app.run(host='0.0.0.0', port=5000, debug=True)

