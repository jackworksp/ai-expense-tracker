"""
PDF Bank Statement Parser
Supports password-protected PDFs and extracts transaction tables
"""
import io
import re
import sys
from datetime import datetime
import pandas as pd
import pdfplumber
from PyPDF2 import PdfReader
from PyPDF2.errors import FileNotDecryptedError

# Redirect stdout to both console and file
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger('pdf_parser.log')


class PDFStatementParser:
    """Parse bank statements from PDF files"""
    
    def __init__(self):
        self.supported_banks = ['hdfc', 'sbi', 'icici', 'axis', 'kotak']
    
    def is_password_protected(self, pdf_file):
        """Check if PDF is password protected"""
        try:
            pdf_file.seek(0)
            reader = PdfReader(pdf_file)
            # Try to access first page
            _ = len(reader.pages)
            return False
        except FileNotDecryptedError:
            return True
        except Exception as e:
            print(f"Error checking PDF protection: {e}")
            return False
        finally:
            pdf_file.seek(0)
    
    def verify_password(self, pdf_file, password):
        """Verify if password is correct for PDF"""
        try:
            pdf_file.seek(0)
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                result = reader.decrypt(password)
                return result != 0  # 0 means failed, 1 or 2 means success
            return True
        except Exception as e:
            print(f"Error verifying password: {e}")
            return False
        finally:
            pdf_file.seek(0)
    
    def parse_pdf(self, pdf_file, password=None, bank_format='auto'):
        """
        Parse PDF bank statement and extract transactions
        
        Args:
            pdf_file: File object or path to PDF
            password: Optional password for encrypted PDFs
            bank_format: Bank format hint (icici, hdfc, sbi, axis, etc.) for better parsing
            
        Returns:
            DataFrame with parsed transactions
        """
        self.bank_format = bank_format
        print(f"Parsing PDF with bank_format hint: {bank_format}")
        
        transactions = None
        
        # Strategy 1: PyMuPDF (New, robust table extraction)
        try:
            print("Attempting parsing with PyMuPDF...")
            transactions = self._parse_with_pymupdf(pdf_file, password)
        except Exception as e:
            print(f"PyMuPDF failed: {e}")
            import traceback
            traceback.print_exc()
        
        # Strategy 2: pdfplumber (Legacy table extraction)
        if transactions is None or transactions.empty:
            try:
                print("Attempting parsing with pdfplumber...")
                transactions = self._parse_with_pdfplumber(pdf_file, password)
            except Exception as e:
                print(f"pdfplumber failed: {e}")
                
        # Strategy 3: Text fallback
        if transactions is None or transactions.empty:
            try:
                print("Attempting parsing with PyPDF2 (Text)...")
                transactions = self._parse_with_pypdf2(pdf_file, password)
            except Exception as e:
                print(f"PyPDF2 failed: {e}")
        
        if transactions is None or transactions.empty:
            raise ValueError("Could not extract transactions from PDF")
        
        return self._clean_transactions(transactions)

    def _parse_with_pymupdf(self, pdf_file, password=None):
        """Parse using PyMuPDF (fitz) - often faster and better at table detection"""
        # Lazy import to avoid hard dependency if not installed
        try:
            import fitz
            import pandas as pd
        except ImportError:
            print("PyMuPDF not installed.")
            return None
            
        try:
            pdf_file.seek(0)
            file_bytes = pdf_file.read()
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            
            if doc.needs_pass:
                if password:
                    res = doc.authenticate(password)
                    if not res:
                        raise ValueError("Incorrect password")
                else:
                    raise ValueError("Password required")
            
            all_dfs = []
            
            last_valid_headers = None
            
            print(f"PyMuPDF: Processing {len(doc)} pages...")
            
            for page_num, page in enumerate(doc):
                # Find tables
                tabs = page.find_tables()
                
                if tabs.tables:
                    print(f"   Page {page_num+1}: Found {len(tabs.tables)} tables")
                    for i, tab in enumerate(tabs.tables):
                        try:
                            df = tab.to_pandas()
                            
                            # PyMuPDF sometimes creates extra columns from wrapped text
                            # Keep only expected columns (typically 8 for bank statements)
                            expected_col_count = 8
                            if len(df.columns) > expected_col_count:
                                df = df.iloc[:, :expected_col_count]
                            
                            # Clean up headers if they look like row numbers or junk (like "Col0", "0", "1")
                            # Check if ANY column looks like a generic placeholder
                            cols_are_generic = False
                            if all(isinstance(c, int) for c in df.columns) or \
                               all(str(c).isdigit() for c in df.columns) or \
                               any(str(c).startswith('Col') for c in df.columns):
                                cols_are_generic = True
                            
                            if cols_are_generic:
                                # If first row looks like a header (has strings), promote it
                                # Heuristic: if first row has 'Date' or 'Amount'
                                if not df.empty:
                                    first_row = df.iloc[0].astype(str).str.lower().tolist()
                                    if any('date' in c for c in first_row) or any('amount' in c for c in first_row):
                                        new_header = df.iloc[0].tolist()
                                        
                                        # Deduplicate headers if necessary (handle default empty strings etc)
                                        if len(new_header) != len(set(new_header)):
                                            from collections import Counter
                                            counts = Counter()
                                            deduped = []
                                            for h in new_header:
                                                h_str = str(h) # Ensure string
                                                counts[h_str] += 1
                                                if counts[h_str] > 1:
                                                    deduped.append(f"{h_str}_{counts[h_str]}")
                                                else:
                                                    deduped.append(h_str)
                                            new_header = deduped
                                            
                                        df = df[1:]
                                        df.columns = new_header
                                        # Reset index
                                        df = df.reset_index(drop=True)
                                        cols_are_generic = False # Now valid
                            
                            # If we still have generic columns, try to use previous headers
                            if cols_are_generic and last_valid_headers is not None:
                                if len(df.columns) == len(last_valid_headers):
                                    df.columns = last_valid_headers
                                    cols_are_generic = False
                            
                            # Save valid headers for future
                            if not cols_are_generic:
                                last_valid_headers = df.columns.tolist()
                            
                            all_dfs.append(df)
                        except Exception as e:
                            print(f"Error converting table {i} on page {page_num}: {e}")
            
            if not all_dfs:
                return None
                
            # Merge all
            combined = pd.concat(all_dfs, ignore_index=True)
            print(f"PyMuPDF: Combined into {len(combined)} rows")
            
            # Merge continuation rows (rows without dates are continuations of previous transaction)
            # Find the date column (usually column index 2 = "Transaction Date")
            date_col_idx = 2  # Transaction Date is typically 3rd column
            narration_col_idx = 4  # Transaction Remarks is typically 5th column
            
            if len(combined.columns) > max(date_col_idx, narration_col_idx):
                date_col = combined.columns[date_col_idx]
                narr_col = combined.columns[narration_col_idx]
                
                merged_rows = []
                current_row = None
                
                for idx, row in combined.iterrows():
                    date_val = row.iloc[date_col_idx]
                    
                    # Check if this is a main transaction row (has a date)
                    has_date = pd.notna(date_val) and str(date_val).strip() != '' and \
                               any(c.isdigit() for c in str(date_val))
                    
                    if has_date:
                        # Save previous row if exists
                        if current_row is not None:
                            merged_rows.append(current_row)
                        current_row = row.copy()
                    else:
                        # This is a continuation row - merge narration
                        if current_row is not None:
                            narr_val = row.iloc[narration_col_idx]
                            if pd.notna(narr_val) and str(narr_val).strip():
                                current_narr = str(current_row.iloc[narration_col_idx]) if pd.notna(current_row.iloc[narration_col_idx]) else ''
                                current_row.iloc[narration_col_idx] = current_narr + ' ' + str(narr_val).strip()
                
                # Don't forget the last row
                if current_row is not None:
                    merged_rows.append(current_row)
                
                if merged_rows:
                    combined = pd.DataFrame(merged_rows)
                    print(f"PyMuPDF: After merging continuations: {len(combined)} rows")
            
            # Standardize columns
            return self._standardize_columns(combined)
            
        except Exception as e:
            print(f"PyMuPDF error: {e}")
            return None
        finally:
            if 'doc' in locals():
                doc.close()
    
    def _parse_with_pdfplumber(self, pdf_file, password=None):
        """Parse PDF using pdfplumber for better table extraction"""
        try:
            pdf_file.seek(0)
            all_transactions = []
            last_valid_headers = None
            
            with pdfplumber.open(pdf_file, password=password) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    print(f"\n=== Processing Page {page_num + 1} ===")
                    
                    # Extract tables with adjusted settings for better detection
                    table_settings = {
                        "vertical_strategy": "lines_strict",
                        "horizontal_strategy": "lines_strict",
                        "intersection_y_tolerance": 5,
                        "intersection_x_tolerance": 5,
                    }
                    
                    tables = page.extract_tables(table_settings)
                    
                    print(f"Found {len(tables)} tables on page {page_num + 1}")
                    
                    for table_num, table in enumerate(tables):
                        if table and len(table) > 1:  # Must have at least header + 1 row
                            print(f"\n--- Table {table_num + 1} ---")
                            print(f"Headers (row 0): {table[0]}")
                            print(f"Total rows: {len(table)}")
                            
                            # Show first 3 data rows for debugging
                            for i in range(1, min(4, len(table))):
                                print(f"Row {i}: {table[i]}")
                            
                            # Convert to DataFrame
                            # Check if the first row is a header or data
                            # Heuristic: Check if first col of first row is a date
                            import re
                            first_row_is_data = False
                            if last_valid_headers is not None and len(table[0]) == len(last_valid_headers):
                                # Check if ANY of the first 3 cells looks like a date
                                # (Because col 0 might be S.No)
                                for cell_idx in range(min(3, len(table[0]))):
                                    cell_val = str(table[0][cell_idx]).strip()
                                    if re.match(r'\d{2}[-/\.]\d{2}[-/\.]\d{2,4}', cell_val):
                                        first_row_is_data = True
                                        break
                            
                            if first_row_is_data:
                                print(f"   ℹ️  First row looks like data (found date). Using previous headers.")
                                df = pd.DataFrame(table, columns=last_valid_headers)
                            else:
                                if last_valid_headers:
                                     print(f"   ❓ Header mismatch or no date found. Row[0]: {table[0]}")
                                df = pd.DataFrame(table[1:], columns=table[0])
                            
                            print(f"\nDataFrame shape: {df.shape}")
                            print(f"DataFrame columns: {list(df.columns)}")
                            
                            # Remove empty rows before checking
                            df = df.dropna(how='all')
                            df = df[df.iloc[:, 0].notna()]  # Remove rows where first column is empty
                            
                            if not df.empty:
                                print(f"\nAfter removing empty rows: {df.shape}")
                                print(f"First 3 rows:\n{df.head(3)}")
                                
                                # Check if this looks like a transaction table
                                is_valid = False
                                if self._is_transaction_table(df):
                                    is_valid = True
                                elif first_row_is_data and last_valid_headers is not None:
                                    # If we forced headers, trust it if dimensions match
                                    is_valid = True
                                
                                if is_valid:
                                    print("✅ This looks like a transaction table!")
                                    all_transactions.append(df)
                                    # Save headers for future tables
                                    if not first_row_is_data:
                                        last_valid_headers = list(df.columns)
                                else:
                                    print("❌ Not a transaction table, skipping")
                            else:
                                print("❌ Empty table after removing null rows")
            
            if all_transactions:
                combined_df = pd.concat(all_transactions, ignore_index=True)
                print(f"\n=== Combined all tables: {len(combined_df)} rows ===")
                return self._standardize_columns(combined_df)
            
            print("\n⚠️ No valid tables found, trying text extraction...")
            return None
            
        except Exception as e:
            print(f"pdfplumber parsing failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _parse_with_pypdf2(self, pdf_file, password=None):
        """Fallback parser using PyPDF2 text extraction"""
        try:
            pdf_file.seek(0)
            reader = PdfReader(pdf_file)
            
            if password and reader.is_encrypted:
                reader.decrypt(password)
            
            all_text = []
            for page in reader.pages:
                text = page.extract_text()
                all_text.append(text)
            
            full_text = '\n'.join(all_text)
            
            # Extract transactions from text
            return self._extract_from_text(full_text)
            
        except Exception as e:
            print(f"PyPDF2 parsing failed: {e}")
            return None
    
    def _is_transaction_table(self, df):
        """Check if dataframe looks like a transaction table"""
        if df is None or df.empty:
            return False
        
        # Check for common transaction table headers
        headers = [str(col).lower() for col in df.columns]
        
        # Define keyword groups
        keyword_groups = {
            'date': ['date'],
            'description': ['particulars', 'narration', 'description', 'remarks', 'details'],
            'amount': ['amount', 'debit', 'credit', 'deposit', 'withdrawal', 'dr', 'cr', 'balance']
        }
        
        # Count how many groups have at least one match
        matches = 0
        for group, keywords in keyword_groups.items():
            if any(k in h for k in keywords for h in headers):
                matches += 1
                
        # print(f"   🔍 Table Validation: {matches} keyword matches found in {headers}")
        return matches >= 2
    
    def _standardize_columns(self, df):
        """Standardize column names to expected format - POSITION AWARE for ICICI format"""
        # First, clean the column names
        df.columns = [str(col).strip() for col in df.columns]
        
        # Store original columns for debugging
        print(f"\n🔍 Original columns: {list(df.columns)}")
        print(f"   Column count: {len(df.columns)}")
        
        # ICICI Bank Format Detection
        # Standard ICICI format: DATE | MODE | PARTICULARS | DEPOSITS | WITHDRAWALS | BALANCE
        # Or: DATE | PARTICULARS | DEPOSITS | WITHDRAWALS | BALANCE
        
        # Check if this looks like ICICI/Axis format (typically Date, Narration, Debit, Credit, Balance)
        col_lower = [c.lower() for c in df.columns]
        
        has_deposits = any(k in c for c in col_lower for k in ['deposit', 'credit', 'cr'])
        has_withdrawals = any(k in c for c in col_lower for k in ['withdrawal', 'debit', 'dr'])
        has_balance = any(k in c for c in col_lower for k in ['balance', 'bal'])
        
        if has_deposits and has_withdrawals and has_balance and len(df.columns) >= 5:
            print("✅ Detected ICICI/Axis-style format (DATE | ... | DEBIT | CREDIT | BALANCE)")
            
            # Use POSITION-BASED mapping for ICICI
            new_columns = {}
            
            for idx, col in enumerate(df.columns):
                col_lower_str = col.lower().strip()
                
                # DATE
                if 'date' in col_lower_str:
                    # Avoid 'Value Date' if possible, unless it's the only one? 
                    # For now, map 'Transaction Date' or just 'Date'
                    if 'value' not in col_lower_str:
                        new_columns[col] = 'Date'
                
                # Position 1: Usually MODE (skip)
                elif idx == 1 and 'mode' in col_lower_str:
                    new_columns[col] = 'Mode'
                
                # PARTICULARS/Narration/Remarks
                elif any(k in col_lower_str for k in ['particular', 'description', 'narration', 'remarks']):
                    new_columns[col] = 'Narration'
                
                # DEPOSITS/CREDIT - MUST come before BALANCE in position
                elif any(k in col_lower_str for k in ['deposit', 'credit', 'cr']):
                    new_columns[col] = 'Deposit'
                    print(f"   📥 Column '{col}' (position {idx}) → Deposit")
                
                # WITHDRAWALS/DEBIT - MUST come after DEPOSITS, before BALANCE
                elif any(k in col_lower_str for k in ['withdrawal', 'debit', 'dr']):
                    new_columns[col] = 'Withdrawal'
                    print(f"   📤 Column '{col}' (position {idx}) → Withdrawal")
                
                # BALANCE - MUST be the LAST amount column
                elif 'balance' in col_lower_str:
                    # CRITICAL: Only map balance if we've already found Deposit AND Withdrawal
                    if 'Deposit' in new_columns.values() and 'Withdrawal' in new_columns.values():
                        new_columns[col] = 'Balance'
                        print(f"   💰 Column '{col}' (position {idx}) → Balance")
                    else:
                        print(f"   ⚠️ Skipping '{col}' - waiting for Deposits/Withdrawals first")
            
            # Safety check: If we have columns but didn't map deposits/withdrawals
            # Use position-based fallback
            if 'Deposit' not in new_columns.values() or 'Withdrawal' not in new_columns.values():
                print("   ⚠️ Fallback to position-based mapping")
                
                for idx, col in enumerate(df.columns):
                    # Skip if already mapped
                    if col in new_columns:
                        continue
                    
                    # Assume standard 5 or 6 column format
                    # DATE | MODE(opt) | PARTICULARS | DEPOSITS | WITHDRAWALS | BALANCE
                    if len(df.columns) == 6:
                        if idx == 3: new_columns[col] = 'Deposit'
                        elif idx == 4: new_columns[col] = 'Withdrawal'
                        elif idx == 5: new_columns[col] = 'Balance'
                    elif len(df.columns) == 5:
                        if idx == 2: new_columns[col] = 'Deposit'
                        elif idx == 3: new_columns[col] = 'Withdrawal'
                        elif idx == 4: new_columns[col] = 'Balance'
        
        else:
            print("❌ Not ICICI format, using name-based mapping")
            
            # Fallback to name-based mapping for other banks
            new_columns = {}
            used_targets = set()
            
            exact_mappings = {
                'date': 'Date',
                'transaction date': 'Date',
                'txn date': 'Date',
                'value date': 'Date',
                'narration': 'Narration',
                'particulars': 'Narration',
                'description': 'Narration',
                'txn description': 'Narration',
                'remarks': 'Narration',
                'ref no': 'Narration',
                'mode': 'Mode',
                'withdrawal': 'Withdrawal',
                'withdrawals': 'Withdrawal',
                'withdrawl': 'Withdrawal',
                'debit': 'Withdrawal',
                'dr': 'Withdrawal',
                'deposit': 'Deposit',
                'deposits': 'Deposit',
                'credit': 'Deposit',
                'cr': 'Deposit',
                'balance': 'Balance',
                'bal': 'Balance',
            }
            
            for col in df.columns:
                col_lower = col.lower().strip()
                if col_lower in exact_mappings:
                    target = exact_mappings[col_lower]
                    if target not in used_targets:
                        new_columns[col] = target
                        used_targets.add(target)
        
        # Apply the mappings
        if new_columns:
            df = df.rename(columns=new_columns)
            print(f"✅ Mapped: {new_columns}")
            print(f"✅ Final columns: {list(df.columns)}\n")
        
        return df
    
    def _extract_from_text(self, text):
        """Extract transactions from raw text - ICICI format aware"""
        lines = text.split('\n')
        transactions = []
        
        print("\n📄 Extracting from text (fallback method)...")
        print(f"   Total lines in PDF: {len(lines)}")
        
        # Detect Bank (Simple heuristic)
        is_icici = "ICICI BANK" in text.upper() or "ICICI" in text.upper()
        if is_icici:
            print("   🏦 Detected ICICI Bank Statement - Applying custom logic.")
        else:
            print("   🏦 Standard parsing mode (Non-ICICI).")

        # Pattern for common transaction formats
        # Date format: DD-MM-YYYY or DD/MM/YYYY
        date_pattern = r'(\d{2}[-/.]\d{2}[-/.]\d{4})'
        
        # Regex for amounts: 
        # - Must handle commas: 1,00,000.00
        # - Must handle decimals: 500.00
        
        if is_icici:
             # ICICI Specific: Removed leading \b to allow matching merged text like "RefNo8500.00" -> extraction "8500.00"
            amount_pattern = r'((?:Rs\.? ?)?[\d,]+\.\d{2})\b' 
        else:
            # Standard Strict: Requires word boundary to avoid matching inside strings
            amount_pattern = r'\b((?:Rs\.? ?)?[\d,]+\.\d{2})\b'
        
        in_transaction_section = False
        lines_checked = 0
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Skip empty lines
            if not line:
                i += 1
                continue
            
            # Check for section headers
            upper_line = line.upper()
            if ('PARTICULARS' in upper_line or 'DESCRIPTION' in upper_line or 'REMARKS' in upper_line) and \
               ('DEPOSITS' in upper_line or 'WITHDRAWALS' in upper_line or 'DEBIT' in upper_line or 'CREDIT' in upper_line or 'DR' in upper_line):
                in_transaction_section = True
                print(f"✅ Found transaction section header at line {i}: {line}")
                i += 1
                continue
            
            # Alternative: Date + Debit/Credit check
            if ('DATE' in upper_line) and ('DEBIT' in upper_line or 'CREDIT' in upper_line) and 'BALANCE' in upper_line:
                in_transaction_section = True
                print(f"✅ Found transaction section header (Date variant) at line {i}: {line}")
                i += 1
                continue
            
            # If we haven't found the header yet, skip (unless we're deep in the file and missed it)
            if not in_transaction_section and i < 50:
                i += 1
                continue
                
            lines_checked += 1
            
            # 1. Look for Date at start of line
            date_match = re.search(date_pattern, line)
            if date_match:
                date = date_match.group(1)
                
                # We found a transaction start!
                # Now we need to find the amounts. They might be on this line or subsequent lines.
                # Narration is everything in between.
                
                print(f"\n🔍 Analyzing transaction block starting at line {i}: {line[:60]}...")
                
                # Check current line for amounts first
                amounts_in_line = re.findall(amount_pattern, line)
                
                # If current line has at least 2 amounts (Amount + Balance) or 3 (Dep + With + Bal)
                # AND it's not just the date line (sometimes dates match amount pattern partially depending on regex)
                
                full_narration_lines = []
                amount_line = None
                amount_values = []
                
                # Start collecting narration from current line (after date)
                post_date_text = line[date_match.end():].strip()
                if post_date_text:
                    full_narration_lines.append(post_date_text)
                
                # Scan ahead for the line with amounts
                # We stop if we find a new date or run out of lines
                j = 1
                found_amounts = False
                
                # Check current line first!
                if len(amounts_in_line) >= 2:
                    amount_line = line
                    amount_values = amounts_in_line
                    found_amounts = True
                    # Remove amounts from narration if they are in the first line
                    # (This is rare for multi-line, usually amounts are last)
                    pass 
                
                while not found_amounts and j < 8 and (i + j) < len(lines):
                    next_line = lines[i + j].strip()
                    
                    # Stop if next line looks like a new transaction date
                    if re.match(date_pattern, next_line):
                        break
                        
                    # Check for amounts in this next line
                    # We are looking for the FINAL line of the transaction which usually holds the amounts
                    # It typically looks like: "ReferenceNo / 500.00 12,345.67"
                    
                    next_amounts = re.findall(amount_pattern, next_line)
                    
                    if len(next_amounts) >= 1:
                        # Validation: Are these really amounts?
                        # ICICI lines often end with the Balance.
                        # If we have 2 numbers, it's likely [TransactionAmount, Balance]
                        if len(next_amounts) >= 2:
                            amount_line = next_line
                            amount_values = next_amounts
                            found_amounts = True
                            # Don't add this line to narration yet, we might need to split it
                            break
                    
                    # If this isn't the amount line, it's part of narration
                    if next_line:
                        full_narration_lines.append(next_line)
                    j += 1
                
                if found_amounts:
                    # We found the amounts!
                    
                    # Process the amount line to separate Narration parts from Amount parts
                    # (In case the amount line also has text like "RefNo / 500.00")
                    
                    # The amounts are usually at the end of the line.
                    # Everything before the first amount is part of narration/ref string.
                    
                    first_amount_str = amount_values[0]
                    split_index = amount_line.find(first_amount_str)
                    
                    if amount_line != line:
                        # If amount line is different from date line
                        extra_narration = amount_line[:split_index].strip()
                        if extra_narration:
                            full_narration_lines.append(extra_narration)
                    
                    # Construct full narration
                    full_narration = " ".join(full_narration_lines)
                    # Clean up multiple spaces
                    full_narration = re.sub(r'\s+', ' ', full_narration).strip()
                    
                    # Parse amounts
                    # Typically: [Deposit, Withdrawal, Balance] or [Amount, Balance]
                    # We need to rely on the column headers usually, but here we are in text textraction.
                    # Heuristic: Balance is always the LAST number.
                    # The number before it is the Transaction Amount.
                    # Whether it is Credit or Debit depends on context or column layout (impossible to know for sure in text stream without alignment).
                    # HOWEVER, for ICICI specifically:
                    # Format: DEPOSITS WITHDRAWALS BALANCE
                    # If there are 3 numbers: Deposit, Withdrawal, Balance
                    # If there are 2 numbers: It could be (Deposit, Balance) or (Withdrawal, Balance)
                    # Usually, the empty column is just missing.
                    
                    # Let's clean the values first
                    cleaned_values = [float(re.sub(r'[^\d.]', '', x)) for x in amount_values]
                    
                    balance = cleaned_values[-1]
                    transaction_amt = cleaned_values[-2] if len(cleaned_values) >= 2 else 0
                    
                    deposit = 0.0
                    withdrawal = 0.0
                    
                    if len(cleaned_values) >= 3:
                         deposit = cleaned_values[-3]
                         withdrawal = cleaned_values[-2]
                    else:
                        # Ambiguous case. 
                        # We will start by assuming it's a Withdrawal (Debit) as they are more common.
                        # Unless narration suggests credit.
                        if 'CREDIT' in full_narration.upper() or ' CR ' in full_narration.upper():
                            deposit = transaction_amt
                        else:
                            withdrawal = transaction_amt

                    transaction = {
                        'Date': date,
                        'Narration': full_narration,
                        'Deposit': deposit,
                        'Withdrawal': withdrawal,
                        'Balance': balance
                    }
                    
                    # Refinement: Balance Check (Only active for ICICI to be safe)
                    # AND Correction if parsing failed (e.g. merged digits)
                    if transactions and is_icici:
                        prev_bal = transactions[-1]['Balance']
                        curr_bal = balance
                        expected_delta = round(curr_bal - prev_bal, 2)
                        absolute_delta = abs(expected_delta)
                        
                        # Logic 1: Determine Direction (Credit/Debit) based on balance change
                        is_withdrawal_bal = expected_delta < 0
                        is_deposit_bal = expected_delta > 0
                        
                        # Logic 2: Verify Amount
                        # Extracted amount: transaction_amt
                        # Expected amount: absolute_delta
                        
                        # Check if extracted amount is roughly equal to expected amount
                        if abs(absolute_delta - transaction_amt) < 1.0:
                             # All good, just ensure direction is correct
                             if is_withdrawal_bal:
                                 transaction['Withdrawal'] = transaction_amt
                                 transaction['Deposit'] = 0.0
                             elif is_deposit_bal:
                                 transaction['Deposit'] = transaction_amt
                                 transaction['Withdrawal'] = 0.0
                        
                        else:
                            # Mismatch! The parsing might have failed (e.g. "CC85001" instead of "5001")
                            print(f"   ⚠️ Balance Mismatch! Extracted: {transaction_amt}, Expected from Delta: {absolute_delta}")
                            
                            # Correction Strategy:
                            # If the Extracted amount ENDS WITH the Expected amount string (roughly),
                            # it's a very strong signal of merged prefix characters.
                            extracted_str = str(int(transaction_amt)) if transaction_amt.is_integer() else str(transaction_amt)
                            expected_str = str(int(absolute_delta)) if absolute_delta.is_integer() else str(absolute_delta)
                            
                            if expected_str in extracted_str and len(extracted_str) > len(expected_str):
                                print(f"   🛠️ fixing Amount: Detected merged prefix. Correcting {transaction_amt} -> {absolute_delta}")
                                transaction_amt = absolute_delta
                                if is_withdrawal_bal:
                                    transaction['Withdrawal'] = transaction_amt
                                    transaction['Deposit'] = 0.0
                                elif is_deposit_bal:
                                    transaction['Deposit'] = transaction_amt
                                    transaction['Withdrawal'] = 0.0
                            
                            # Fallback: If we trust the balance change more than the text parsing for this specific line
                            # (ICICI statements are mathematically consistent)
                            elif absolute_delta > 0:
                                print(f"   ⚠️ Overriding parsed amount with calculated delta: {absolute_delta}")
                                if is_withdrawal_bal:
                                    transaction['Withdrawal'] = absolute_delta
                                    transaction['Deposit'] = 0.0
                                elif is_deposit_bal:
                                    transaction['Deposit'] = absolute_delta
                                    transaction['Withdrawal'] = 0.0
                    
                    print(f"   ✅ Parsed: {transaction['Date']} | {transaction['Narration'][:30]}... | -{transaction['Withdrawal']} +{transaction['Deposit']} = {transaction['Balance']}")
                    transactions.append(transaction)
                    
                    # Advance main loop index
                    i += j + 1
                    continue
                else:
                    print(f"   ⚠️ Could not find amounts for transaction on {date}")
                    # We failed to find amounts for THIS transaction line.
                    # We should advance 'i' by 1 to process the next line.
                    # IMPORTANT: If the reason we failed is that the immediate next line was a new date,
                    # asking 'i += 1' will correctly test that next line.
                    i += 1
                    continue
            else:
                # No date on this line, just move on
                # print(f"   ⏭️ Skipping line (no date match): {line[:40]}...")
                i += 1
        
        print(f"\n📊 Summary: Checked {lines_checked} lines in transaction section")
        
        if transactions:
            print(f"✅ Extracted {len(transactions)} transactions from text\n")
            return pd.DataFrame(transactions)
        
        print("❌ No transactions found in text\n")
        return None
    
    def _clean_transactions(self, df):
        """Clean and validate transaction data"""
        if df is None or df.empty:
            return df
        
        print(f"Cleaning transactions. Columns: {list(df.columns)}")
        print(f"First few rows before cleaning:\n{df.head(3)}")
        
        # Deduplicate columns (keep first)
        df = df.loc[:, ~df.columns.duplicated()]
        
        # Remove empty rows
        print(f"   📊 After dedup columns: {len(df)} rows")
        df = df.dropna(how='all')
        print(f"   📊 After dropna(all): {len(df)} rows")
        
        # Ensure required columns exist
        required_cols = ['Date', 'Narration']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            error_msg = f"Missing required columns: {', '.join(missing_cols)}. Found: {list(df.columns)}"
            import logging
            logging.getLogger(__name__).error(error_msg)
            raise ValueError(error_msg)
        
        # Clean date column
        if 'Date' in df.columns:
            df['Date'] = df['Date'].astype(str).str.strip()
            # Filter out header rows and invalid dates
            before_date_filter = len(df)
            df = df[df['Date'].str.match(r'\d{2}[-/\.]\d{2}[-/\.]\d{2,4}', na=False)]
            print(f"   📊 After date regex filter: {len(df)} rows (removed {before_date_filter - len(df)})") 
        
        # Clean amount columns - AGGRESSIVE empty cell handling
        for col in ['Withdrawal', 'Deposit', 'Balance', 'Amount']:
            if col in df.columns:
                print(f"\n🧹 Cleaning '{col}' column...")
                print(f"   Sample raw values: {df[col].head(3).tolist()}")
                
                # Step 1: Convert to string and handle None/NaN
                df[col] = df[col].fillna('').astype(str)
                
                # Step 2: Remove commas, whitespace, special chars
                df[col] = df[col].str.replace(',', '', regex=False)
                df[col] = df[col].str.strip()
                
                # Step 3: Replace various forms of empty
                df[col] = df[col].replace('', '0')
                df[col] = df[col].replace('None', '0')
                df[col] = df[col].replace('nan', '0')
                df[col] = df[col].replace('NaN', '0')
                df[col] = df[col].replace('-', '0')  # Some PDFs use '-' for empty
                df[col] = df[col].replace('–', '0')  # Em dash
                df[col] = df[col].replace('—', '0')  # En dash
                
                # Step 4: Convert to numeric (anything non-numeric becomes NaN then 0)
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                
                print(f"   Sample cleaned values: {df[col].head(3).tolist()}")
        
        print(f"\n📊 After cleaning amounts:")
        if 'Withdrawal' in df.columns and 'Deposit' in df.columns:
            print(df[['Date', 'Narration', 'Deposit', 'Withdrawal']].head(5))

        
        # Add missing columns with defaults
        if 'ChqRefNo' not in df.columns:
            df['ChqRefNo'] = ''
        
        if 'ValueDate' not in df.columns:
            df['ValueDate'] = df['Date']
        
        # IMPORTANT: Determine transaction type based on which column has value
        if 'Withdrawal' in df.columns and 'Deposit' in df.columns:
            # Both columns exist - determine type based on which has value
            df['Type'] = df.apply(
                lambda x: 'Debit' if x['Withdrawal'] > 0 else ('Credit' if x['Deposit'] > 0 else 'Unknown'),
                axis=1
            )
            df['Amount'] = df.apply(
                lambda x: x['Withdrawal'] if x['Withdrawal'] > 0 else x['Deposit'],
                axis=1
            )
        elif 'Amount' in df.columns:
            # Only Amount column - assume all are withdrawals
            if 'Withdrawal' not in df.columns:
                df['Withdrawal'] = df['Amount']
            if 'Deposit' not in df.columns:
                df['Deposit'] = 0
            df['Type'] = df.apply(
                lambda x: 'Debit' if x['Withdrawal'] > 0 else 'Credit',
                axis=1
            )
        else:
            # No amount-related columns found
            raise ValueError("No amount columns found in transaction data")
        
        # Filter out rows with zero amounts (likely header repeats or empty rows)
        before_amount_filter = len(df)
        df = df[df['Amount'] > 0]
        print(f"   📊 After Amount > 0 filter: {len(df)} rows (removed {before_amount_filter - len(df)})")
        
        print(f"After type assignment:\n{df[['Date', 'Type', 'Amount', 'Withdrawal', 'Deposit']].head(3)}")
        
        # Convert dates to datetime - TRY MULTIPLE FORMATS
        date_strs = df['Date'].copy() # Keep original strings
        
        # Try DD-MM-YYYY
        df['Date'] = pd.to_datetime(date_strs, format='%d-%m-%Y', errors='coerce')
        
        # If all failed, try DD/MM/YYYY
        if df['Date'].isna().all() and not date_strs.empty:
            print("   ⚠️ DD-MM-YYYY failed, trying DD/MM/YYYY")
            df['Date'] = pd.to_datetime(date_strs, format='%d/%m/%Y', errors='coerce')
            
        # If still failed, try DD.MM.YYYY
        if df['Date'].isna().all() and not date_strs.empty:
            print("   ⚠️ DD/MM/YYYY failed, trying DD.MM.YYYY")
            df['Date'] = pd.to_datetime(date_strs, format='%d.%m.%Y', errors='coerce')
            
        # If still failed, try generic parser
        if df['Date'].isna().all() and not date_strs.empty:
            print("   ⚠️ Explicit formats failed, trying generic parser")
            df['Date'] = pd.to_datetime(date_strs, dayfirst=True, errors='coerce')
        
        # Remove rows with invalid dates
        df = df.dropna(subset=['Date'])
        
        # Reset index
        df = df.reset_index(drop=True)
        
        print(f"Final transaction count: {len(df)}")
        
        return df
    
    def detect_bank(self, pdf_file):
        """
        Detect which bank the statement is from
        
        Args:
            pdf_file: File object or path to PDF
            
        Returns:
            Bank name or 'unknown'
        """
        try:
            pdf_file.seek(0)
            reader = PdfReader(pdf_file)
            
            # Get first page text
            first_page = reader.pages[0].extract_text().lower()
            
            bank_indicators = {
                'hdfc': ['hdfc', 'housing development finance'],
                'sbi': ['state bank of india', 'sbi'],
                'icici': ['icici bank', 'icici'],
                'axis': ['axis bank', 'axis'],
                'kotak': ['kotak mahindra', 'kotak'],
            }
            
            for bank, keywords in bank_indicators.items():
                if any(keyword in first_page for keyword in keywords):
                    return bank
            
            return 'unknown'
            
        except Exception as e:
            print(f"Error detecting bank: {e}")
            return 'unknown'
        finally:
            pdf_file.seek(0)


# Utility function for easy import
def parse_bank_statement_pdf(pdf_file, password=None):
    """
    Parse a bank statement PDF file
    
    Args:
        pdf_file: File object or path to PDF file
        password: Optional password for encrypted PDFs
        
    Returns:
        pandas DataFrame with transaction data
    """
    parser = PDFStatementParser()
    return parser.parse_pdf(pdf_file, password)

