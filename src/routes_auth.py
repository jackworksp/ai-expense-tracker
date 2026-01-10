"""
User authentication routes
"""
from flask import Blueprint, request, jsonify
from .database import SessionLocal, User, UserProfile
from .auth import (
    hash_password, verify_password, generate_token,
    login_required, validate_email, validate_password
)
from datetime import datetime

auth_bp = Blueprint('auth', __name__, url_prefix='/api/auth')


@auth_bp.route('/signup', methods=['POST'])
def signup():
    """Register a new user"""
    try:
        data = request.json
        
        # Validate required fields
        email = data.get('email', '').strip()
        username = data.get('username', '').strip()
        password = data.get('password', '')
        
        if not all([email, username, password]):
            return jsonify({'error': 'Email, username, and password are required'}), 400
        
        # Validate email format
        if not validate_email(email):
            return jsonify({'error': 'Invalid email format'}), 400
        
        # Validate password strength
        is_valid, error_msg = validate_password(password)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        # Check if user already exists
        db = SessionLocal()
        try:
            existing_user = db.query(User).filter(
                (User.email == email) | (User.username == username)
            ).first()
            
            if existing_user:
                if existing_user.email == email:
                    return jsonify({'error': 'Email already registered'}), 409
                else:
                    return jsonify({'error': 'Username already taken'}), 409
            
            # Create new user
            hashed_pwd = hash_password(password)
            new_user = User(
                email=email,
                username=username,
                hashed_password=hashed_pwd,
                created_at=datetime.utcnow()
            )
            
            db.add(new_user)
            db.commit()
            db.refresh(new_user)
            
            # Create user profile with default preferences
            user_profile = UserProfile(
                user_id=new_user.id,
                min_confidence_threshold=0.65,
                auto_categorize=True,
                show_explicit_content=True,
                currency='INR',
                language='en',
                theme='dark',
                email_notifications=True,
                weekly_report=False,
                budget_alerts=True,
                default_view='dashboard',
                items_per_page=25,
                date_format='DD/MM/YYYY'
            )
            
            db.add(user_profile)
            db.commit()
            
            # Generate JWT token
            token = generate_token(new_user.id, new_user.email)
            
            return jsonify({
                'message': 'User created successfully',
                'token': token,
                'user': {
                    'id': new_user.id,
                    'email': new_user.email,
                    'username': new_user.username,
                    'created_at': new_user.created_at.isoformat()
                }
            }), 201
            
        finally:
            db.close()
            
    except Exception as e:
        return jsonify({'error': f'Registration failed: {str(e)}'}), 500


@auth_bp.route('/login', methods=['POST'])
def login():
    """Authenticate user and return JWT token"""
    try:
        data = request.json
        
        # Get credentials
        email = data.get('email', '').strip()
        password = data.get('password', '')
        
        if not email or not password:
            return jsonify({'error': 'Email and password are required'}), 400
        
        # Find user
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.email == email).first()
            
            if not user:
                return jsonify({'error': 'Invalid email or password'}), 401
            
            # Verify password
            if not verify_password(password, user.hashed_password):
                return jsonify({'error': 'Invalid email or password'}), 401
            
            # Get user profile
            profile = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
            
            # Generate token
            token = generate_token(user.id, user.email)
            
            return jsonify({
                'message': 'Login successful',
                'token': token,
                'user': {
                    'id': user.id,
                    'email': user.email,
                    'username': user.username,
                    'created_at': user.created_at.isoformat(),
                    'preferences': {
                        'theme': profile.theme if profile else 'dark',
                        'currency': profile.currency if profile else 'INR',
                        'language': profile.language if profile else 'en'
                    }
                }
            }), 200
            
        finally:
            db.close()
            
    except Exception as e:
        return jsonify({'error': f'Login failed: {str(e)}'}), 500


@auth_bp.route('/me', methods=['GET'])
@login_required
def get_current_user_info(current_user):
    """Get current authenticated user info"""
    try:
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.id == current_user['user_id']).first()
            
            if not user:
                return jsonify({'error': 'User not found'}), 404
            
            profile = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
            
            return jsonify({
                'user': {
                    'id': user.id,
                    'email': user.email,
                    'username': user.username,
                    'created_at': user.created_at.isoformat(),
                    'profile': {
                        'min_confidence_threshold': profile.min_confidence_threshold if profile else 0.65,
                        'auto_categorize': profile.auto_categorize if profile else True,
                        'show_explicit_content': profile.show_explicit_content if profile else True,
                        'currency': profile.currency if profile else 'INR',
                        'language': profile.language if profile else 'en',
                        'theme': profile.theme if profile else 'dark',
                        'email_notifications': profile.email_notifications if profile else True,
                        'weekly_report': profile.weekly_report if profile else False,
                        'budget_alerts': profile.budget_alerts if profile else True,
                        'default_view': profile.default_view if profile else 'dashboard',
                        'items_per_page': profile.items_per_page if profile else 25,
                        'date_format': profile.date_format if profile else 'DD/MM/YYYY',
                        'model_accuracy': profile.model_accuracy if profile else None,
                        'last_trained': profile.last_trained.isoformat() if profile and profile.last_trained else None,
                        'total_confirmations': profile.total_confirmations if profile else 0
                    }
                }
            }), 200
            
        finally:
            db.close()
            
    except Exception as e:
        return jsonify({'error': f'Failed to fetch user info: {str(e)}'}), 500


@auth_bp.route('/preferences', methods=['PUT'])
@login_required
def update_preferences(current_user):
    """Update user preferences"""
    try:
        data = request.json
        
        db = SessionLocal()
        try:
            profile = db.query(UserProfile).filter(
                UserProfile.user_id == current_user['user_id']
            ).first()
            
            if not profile:
                return jsonify({'error': 'User profile not found'}), 404
            
            # Update preferences
            if 'min_confidence_threshold' in data:
                threshold = float(data['min_confidence_threshold'])
                if 0.0 <= threshold <= 1.0:
                    profile.min_confidence_threshold = threshold
            
            if 'auto_categorize' in data:
                profile.auto_categorize = bool(data['auto_categorize'])
            
            if 'show_explicit_content' in data:
                profile.show_explicit_content = bool(data['show_explicit_content'])
            
            if 'currency' in data:
                profile.currency = str(data['currency'])[:10]
            
            if 'language' in data:
                profile.language = str(data['language'])[:10]
            
            if 'theme' in data:
                allowed_themes = ['light', 'dark', 'auto']
                theme = str(data['theme']).lower()
                if theme in allowed_themes:
                    profile.theme = theme
            
            if 'email_notifications' in data:
                profile.email_notifications = bool(data['email_notifications'])
            
            if 'weekly_report' in data:
                profile.weekly_report = bool(data['weekly_report'])
            
            if 'budget_alerts' in data:
                profile.budget_alerts = bool(data['budget_alerts'])
            
            if 'default_view' in data:
                profile.default_view = str(data['default_view'])[:50]
            
            if 'items_per_page' in data:
                items = int(data['items_per_page'])
                if 10 <= items <= 100:
                    profile.items_per_page = items
            
            if 'date_format' in data:
                allowed_formats = ['DD/MM/YYYY', 'MM/DD/YYYY', 'YYYY-MM-DD']
                date_fmt = str(data['date_format']).upper()
                if date_fmt in allowed_formats:
                    profile.date_format = date_fmt
            
            profile.updated_at = datetime.utcnow()
            
            db.commit()
            db.refresh(profile)
            
            return jsonify({
                'message': 'Preferences updated successfully',
                'preferences': {
                    'min_confidence_threshold': profile.min_confidence_threshold,
                    'auto_categorize': profile.auto_categorize,
                    'show_explicit_content': profile.show_explicit_content,
                    'currency': profile.currency,
                    'language': profile.language,
                    'theme': profile.theme,
                    'email_notifications': profile.email_notifications,
                    'weekly_report': profile.weekly_report,
                    'budget_alerts': profile.budget_alerts,
                    'default_view': profile.default_view,
                    'items_per_page': profile.items_per_page,
                    'date_format': profile.date_format
                }
            }), 200
            
        finally:
            db.close()
            
    except Exception as e:
        return jsonify({'error': f'Failed to update preferences: {str(e)}'}), 500


@auth_bp.route('/change-password', methods=['POST'])
@login_required
def change_password(current_user):
    """Change user password"""
    try:
        data = request.json
        
        current_password = data.get('current_password', '')
        new_password = data.get('new_password', '')
        
        if not current_password or not new_password:
            return jsonify({'error': 'Current and new passwords are required'}), 400
        
        # Validate new password
        is_valid, error_msg = validate_password(new_password)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.id == current_user['user_id']).first()
            
            if not user:
                return jsonify({'error': 'User not found'}), 404
            
            # Verify current password
            if not verify_password(current_password, user.hashed_password):
                return jsonify({'error': 'Current password is incorrect'}), 401
            
            # Update password
            user.hashed_password = hash_password(new_password)
            db.commit()
            
            return jsonify({'message': 'Password changed successfully'}), 200
            
        finally:
            db.close()
            
    except Exception as e:
        return jsonify({'error': f'Failed to change password: {str(e)}'}), 500

