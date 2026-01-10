/**
 * Mobile Preparation Script
 * Prepares the web app for mobile deployment
 */

const fs = require('fs');
const path = require('path');

// Configuration
const CONFIG = {
    API_URL: process.env.API_URL || 'http://54.146.252.207:5000',
    wwwDir: path.join(__dirname, '..', 'www'),
    templatesDir: path.join(__dirname, '..', 'templates'),
    staticDir: path.join(__dirname, '..', 'static')
};

console.log('🚀 Preparing mobile app...\n');

// Create www directory if it doesn't exist
if (!fs.existsSync(CONFIG.wwwDir)) {
    fs.mkdirSync(CONFIG.wwwDir, { recursive: true });
    console.log('✅ Created www directory');
}

// Copy static files
function copyDir(src, dest) {
    if (!fs.existsSync(src)) {
        console.log(`⚠️  Source directory not found: ${src}`);
        return;
    }

    if (!fs.existsSync(dest)) {
        fs.mkdirSync(dest, { recursive: true });
    }

    const entries = fs.readdirSync(src, { withFileTypes: true });

    for (let entry of entries) {
        const srcPath = path.join(src, entry.name);
        const destPath = path.join(dest, entry.name);

        if (entry.isDirectory()) {
            copyDir(srcPath, destPath);
        } else {
            fs.copyFileSync(srcPath, destPath);
        }
    }
}

// Copy static files
if (fs.existsSync(CONFIG.staticDir)) {
    copyDir(CONFIG.staticDir, CONFIG.wwwDir);
    console.log('✅ Copied static files');
}

// Create mobile-specific index.html
const mobileIndexPath = path.join(CONFIG.templatesDir, 'mobile-dashboard.html');
if (fs.existsSync(mobileIndexPath)) {
    let html = fs.readFileSync(mobileIndexPath, 'utf8');
    
    // Inject API URL configuration
    const apiConfigScript = `
    <script>
        // Mobile API Configuration
        window.API_BASE_URL = '${CONFIG.API_URL}';
        console.log('API Base URL:', window.API_BASE_URL);
    </script>
    `;
    
    // Insert before closing </head> tag
    html = html.replace('</head>', apiConfigScript + '</head>');
    
    // Write to www directory
    fs.writeFileSync(path.join(CONFIG.wwwDir, 'index.html'), html);
    console.log('✅ Created mobile-optimized dashboard');
} else {
    // Fallback to dashboard.html if mobile-dashboard doesn't exist
    const dashboardPath = path.join(CONFIG.templatesDir, 'dashboard.html');
    if (fs.existsSync(dashboardPath)) {
        let html = fs.readFileSync(dashboardPath, 'utf8');
        
        // Inject API URL
        const apiScript = `<script>window.API_BASE_URL = '${CONFIG.API_URL}';</script>`;
        html = html.replace('</head>', apiScript + '</head>');
        
        fs.writeFileSync(path.join(CONFIG.wwwDir, 'index.html'), html);
        console.log('✅ Created mobile index.html from dashboard');
    } else {
        console.log('⚠️  Dashboard template not found, creating basic index.html');
        
        // Create basic mobile index
        const basicHTML = `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
    <meta name="theme-color" content="#1a1a2e">
    <title>AI Expense Tracker</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #fff;
            min-height: 100vh;
            padding: env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left);
        }
        
        .container {
            max-width: 600px;
            margin: 0 auto;
            padding: 20px;
        }
        
        h1 {
            font-size: 28px;
            margin-bottom: 20px;
            text-align: center;
            margin-top: 40px;
        }
        
        .card {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }
        
        .btn {
            display: block;
            width: 100%;
            padding: 16px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
            border-radius: 12px;
            color: white;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            margin-bottom: 12px;
            transition: transform 0.2s;
        }
        
        .btn:active {
            transform: scale(0.98);
        }
        
        #status {
            text-align: center;
            padding: 12px;
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.05);
            margin-bottom: 20px;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
        }
        
        .spinner {
            border: 4px solid rgba(255, 255, 255, 0.1);
            border-radius: 50%;
            border-top: 4px solid #667eea;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>💰 AI Expense Tracker</h1>
        
        <div id="status">Connecting to server...</div>
        
        <div class="card">
            <h2>Quick Actions</h2>
            <button class="btn" onclick="navigateTo('dashboard')">📊 Dashboard</button>
            <button class="btn" onclick="navigateTo('upload')">📤 Upload Statement</button>
            <button class="btn" onclick="navigateTo('transactions')">💳 View Transactions</button>
            <button class="btn" onclick="navigateTo('login')">🔐 Login</button>
        </div>
        
        <div id="content" class="card">
            <div class="loading">
                <div class="spinner"></div>
                <p style="margin-top: 16px;">Loading app...</p>
            </div>
        </div>
    </div>
    
    <script>
        // API Configuration
        window.API_BASE_URL = '${CONFIG.API_URL}';
        
        // Check server health
        async function checkHealth() {
            try {
                const response = await fetch(API_BASE_URL + '/api/health');
                const data = await response.json();
                document.getElementById('status').innerHTML = '✅ Connected to server';
                document.getElementById('status').style.background = 'rgba(34, 197, 94, 0.2)';
                document.getElementById('content').style.display = 'none';
                return true;
            } catch (error) {
                document.getElementById('status').innerHTML = '❌ Cannot connect to server';
                document.getElementById('status').style.background = 'rgba(239, 68, 68, 0.2)';
                document.getElementById('content').innerHTML = 
                    '<p>Please ensure the backend server is running at: <br><strong>' + API_BASE_URL + '</strong></p>';
                return false;
            }
        }
        
        function navigateTo(page) {
            window.location.href = page + '.html';
        }
        
        // Initialize
        window.addEventListener('load', () => {
            checkHealth();
        });
    </script>
</body>
</html>`;
        
        fs.writeFileSync(path.join(CONFIG.wwwDir, 'index.html'), basicHTML);
        console.log('✅ Created basic mobile index.html');
    }
}

// Copy HTML templates
const templates = ['mobile-login.html', 'dashboard.html', 'mobile-transactions.html', 'mobile-profile.html', 'mobile-upload.html'];
templates.forEach(template => {
    const srcPath = path.join(CONFIG.templatesDir, template);
    if (fs.existsSync(srcPath)) {
        let html = fs.readFileSync(srcPath, 'utf8');
        
        // Inject API URL
        const apiScript = `<script>window.API_BASE_URL = '${CONFIG.API_URL}';</script>`;
        html = html.replace('</head>', apiScript + '</head>');
        
        // Rename mobile-*.html files in www
        let outputName = template;
        if (template === 'mobile-login.html') outputName = 'login.html';
        if (template === 'mobile-transactions.html') outputName = 'transactions.html';
        if (template === 'mobile-profile.html') outputName = 'profile.html';
        if (template === 'mobile-upload.html') outputName = 'upload.html';
        
        fs.writeFileSync(path.join(CONFIG.wwwDir, outputName), html);
        console.log(`✅ Copied ${outputName}`);
    }
});

// Create .gitignore for mobile builds
const gitignorePath = path.join(__dirname, '.gitignore');
let gitignoreContent = '';

if (fs.existsSync(gitignorePath)) {
    gitignoreContent = fs.readFileSync(gitignorePath, 'utf8');
}

const mobileIgnores = `
# Mobile build files
www/
android/
ios/
node_modules/
*.log
.DS_Store
`;

if (!gitignoreContent.includes('# Mobile build files')) {
    fs.appendFileSync(gitignorePath, mobileIgnores);
    console.log('✅ Updated .gitignore');
}

console.log('\n✨ Mobile preparation complete!');
console.log('\n📱 Next steps:');
console.log('1. npm install');
console.log('2. npx cap add android');
console.log('3. npx cap sync');
console.log('4. npx cap open android');
