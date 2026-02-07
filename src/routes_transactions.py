"""
Transaction Management API Routes
Handles listing, adding, editing, deleting transactions
"""
from flask import Blueprint, request, jsonify
from sqlalchemy import case, extract, func
from datetime import datetime
from .auth import login_required
from .database import db_session, Transaction

transactions_bp = Blueprint('transactions', __name__, url_prefix='/api/transactions')

# Use scoped session
db = db_session

@transactions_bp.teardown_request
def remove_session(exception=None):
    db.remove()


@transactions_bp.route('/', methods=['GET'])
@login_required
def get_transactions(current_user):
    """
    Get all transactions for current user with filtering
    Query params: month, year, category, limit, offset
    """
    user_id = current_user['user_id']
    
    # Build query
    query = db.query(Transaction).filter(Transaction.user_id == user_id)
    
    # Filter by month/year
    month = request.args.get('month', type=int)
    year = request.args.get('year', type=int)
    
    if year:
        query = query.filter(extract('year', Transaction.date) == year)
    if month:
        query = query.filter(extract('month', Transaction.date) == month)
    
    # Filter by category
    category = request.args.get('category')
    if category:
        query = query.filter(Transaction.user_confirmed_category == category)
    
    # Filter by type (Credit/Debit)
    type_filter = request.args.get('type')
    if type_filter:
        # Map frontend 'credit'/'debit' to 'Credit'/'Debit'
        if type_filter.lower() == 'credit':
            query = query.filter(Transaction.transaction_type == 'Credit')
        elif type_filter.lower() == 'debit':
            query = query.filter(Transaction.transaction_type == 'Debit')
    
    # Pagination
    limit = request.args.get('limit', 50, type=int)
    offset = request.args.get('offset', 0, type=int)
    
    # Get total count
    total_count = query.count()
    
    # Order by date desc
    transactions = query.order_by(Transaction.date.desc()).limit(limit).offset(offset).all()
    
    # Serialize
    result = []
    for t in transactions:
        result.append({
            'id': t.id,
            'date': t.date.strftime('%Y-%m-%d'),
            'narration': t.narration,
            'amount': float(t.amount),
            'type': t.transaction_type,
            'category': t.user_confirmed_category or t.predicted_category,
            'confidence': float(t.confidence) if t.confidence else None,
            'is_confirmed': t.is_confirmed,
            'balance': float(t.balance) if t.balance else None,
            'chq_ref_no': t.chq_ref_no
        })
    
    return jsonify({
        'transactions': result,
        'total': total_count,
        'limit': limit,
        'offset': offset
    })


@transactions_bp.route('/summary', methods=['GET'])
@login_required
def get_summary(current_user):
    """Get transaction summary grouped by month/year/category using SQL aggregations"""
    user_id = current_user['user_id']

    # Get month/year from params
    month = request.args.get('month', type=int)
    year = request.args.get('year', type=int)

    # Build shared filters
    filters = [Transaction.user_id == user_id]
    if year:
        filters.append(extract('year', Transaction.date) == year)
    if month:
        filters.append(extract('month', Transaction.date) == month)

    # --- Totals via SQL aggregation (single query) ---
    totals = db.query(
        func.coalesce(func.sum(
            case((Transaction.transaction_type == 'Debit', Transaction.amount), else_=0)
        ), 0).label('total_debit'),
        func.coalesce(func.sum(
            case((Transaction.transaction_type == 'Credit', Transaction.amount), else_=0)
        ), 0).label('total_credit'),
        func.count(Transaction.id).label('transaction_count')
    ).filter(*filters).one()

    total_debit = float(totals.total_debit)
    total_credit = float(totals.total_credit)
    transaction_count = int(totals.transaction_count)

    # --- Category breakdown via SQL aggregation (single query) ---
    category_col = func.coalesce(
        Transaction.user_confirmed_category,
        Transaction.predicted_category,
        'Uncategorized'
    )
    breakdown_rows = db.query(
        category_col.label('category'),
        func.coalesce(func.sum(
            case((Transaction.transaction_type == 'Debit', Transaction.amount), else_=0)
        ), 0).label('debit'),
        func.coalesce(func.sum(
            case((Transaction.transaction_type == 'Credit', Transaction.amount), else_=0)
        ), 0).label('credit'),
        func.count(Transaction.id).label('count')
    ).filter(*filters).group_by(category_col).all()

    category_breakdown = {}
    for row in breakdown_rows:
        category_breakdown[row.category] = {
            'debit': float(row.debit),
            'credit': float(row.credit),
            'count': int(row.count)
        }

    return jsonify({
        'total_debit': total_debit,
        'total_credit': total_credit,
        'net': total_credit - total_debit,
        'transaction_count': transaction_count,
        'category_breakdown': category_breakdown
    })


@transactions_bp.route('/', methods=['POST'])
@login_required
def add_transaction(current_user):
    """Add a new transaction manually"""
    user_id = current_user['user_id']
    data = request.get_json()
    
    # Validate required fields
    required_fields = ['date', 'amount', 'type', 'category']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    # Parse date
    try:
        date = datetime.strptime(data['date'], '%Y-%m-%d')
    except ValueError:
        return jsonify({'error': 'Invalid date format. Use YYYY-MM-DD'}), 400
    
    # Validate type
    if data['type'] not in ['Debit', 'Credit']:
        return jsonify({'error': 'Type must be Debit or Credit'}), 400
    
    # Create transaction
    transaction = Transaction(
        user_id=user_id,
        date=date,
        narration=data.get('narration', ''),
        amount=float(data['amount']),
        transaction_type=data['type'],
        user_confirmed_category=data['category'],
        is_confirmed=True,
        category_source='user',
        chq_ref_no=data.get('chq_ref_no', ''),
        balance=data.get('balance')
    )
    
    try:
        db.add(transaction)
        db.commit()
        
        return jsonify({
            'message': 'Transaction added successfully',
            'transaction': {
                'id': transaction.id,
                'date': transaction.date.strftime('%Y-%m-%d'),
                'amount': float(transaction.amount),
                'type': transaction.transaction_type,
                'category': transaction.user_confirmed_category
            }
        }), 201
    except Exception as e:
        db.rollback()
        return jsonify({'error': f'Database error: {str(e)}'}), 500


@transactions_bp.route('/<int:transaction_id>', methods=['PUT'])
@login_required
def update_transaction(current_user, transaction_id):
    """Update a transaction"""
    user_id = current_user['user_id']
    
    transaction = db.query(Transaction).filter(
        Transaction.id == transaction_id,
        Transaction.user_id == user_id
    ).first()
    
    if not transaction:
        return jsonify({'error': 'Transaction not found'}), 404
    
    data = request.get_json()
    
    # Update fields
    if 'date' in data:
        try:
            transaction.date = datetime.strptime(data['date'], '%Y-%m-%d')
        except ValueError:
            return jsonify({'error': 'Invalid date format'}), 400
    
    if 'amount' in data:
        transaction.amount = float(data['amount'])
    
    if 'type' in data:
        if data['type'] not in ['Debit', 'Credit']:
            return jsonify({'error': 'Invalid type'}), 400
        transaction.transaction_type = data['type']
    
    if 'category' in data:
        transaction.user_confirmed_category = data['category']
        transaction.is_confirmed = True
    
    if 'narration' in data:
        transaction.narration = data['narration']
    
    try:
        db.commit()
        return jsonify({'message': 'Transaction updated successfully'})
    except Exception as e:
        db.rollback()
        return jsonify({'error': f'Database error: {str(e)}'}), 500


@transactions_bp.route('/<int:transaction_id>', methods=['DELETE'])
@login_required
def delete_transaction(current_user, transaction_id):
    """Delete a transaction"""
    user_id = current_user['user_id']
    
    transaction = db.query(Transaction).filter(
        Transaction.id == transaction_id,
        Transaction.user_id == user_id
    ).first()
    
    if not transaction:
        return jsonify({'error': 'Transaction not found'}), 404
    
    try:
        db.delete(transaction)
        db.commit()
        return jsonify({'message': 'Transaction deleted successfully'})
    except Exception as e:
        db.rollback()
        return jsonify({'error': f'Database error: {str(e)}'}), 500


@transactions_bp.route('/', methods=['DELETE'])
@login_required
def delete_all_transactions(current_user):
    """Delete all transactions for the current user"""
    user_id = current_user['user_id']
    
    try:
        db.query(Transaction).filter(Transaction.user_id == user_id).delete()
        db.commit()
        return jsonify({'message': 'All transactions deleted successfully'})
    except Exception as e:
        db.rollback()
        return jsonify({'error': f'Database error: {str(e)}'}), 500



@transactions_bp.route('/months', methods=['GET'])
@login_required
def get_available_months(current_user):
    """Get list of months that have transactions"""
    user_id = current_user['user_id']
    
    # Get distinct year-month combinations
    results = db.query(
        extract('year', Transaction.date).label('year'),
        extract('month', Transaction.date).label('month')
    ).filter(
        Transaction.user_id == user_id
    ).group_by('year', 'month').order_by('year desc', 'month desc').all()
    
    months = []
    for result in results:
        months.append({
            'year': int(result.year),
            'month': int(result.month),
            'label': f"{datetime(1900, int(result.month), 1).strftime('%B')} {int(result.year)}"
        })
    
    return jsonify({'months': months})


@transactions_bp.route('/categories', methods=['GET'])
@login_required
def get_used_categories(current_user):
    """Get list of categories used in transactions"""
    user_id = current_user['user_id']
    
    # Get distinct categories
    results = db.query(Transaction.user_confirmed_category).filter(
        Transaction.user_id == user_id,
        Transaction.user_confirmed_category.isnot(None)
    ).distinct().all()
    
    categories = [r[0] for r in results if r[0]]
    
    return jsonify({'categories': sorted(categories)})

