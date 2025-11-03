"""
Enhanced Local RAG Fraud Detection System
With additional columns: cc_num, street, zip
"""

import numpy as np
import pandas as pd
import os
import torch
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoModelForCausalLM, AutoTokenizer
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_PATH = "/content/drive/MyDrive/Fraud detection/fraudTrain.csv"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
LLM_MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

# Similarity thresholds
VERY_SIMILAR_THRESHOLD = 50.0
SIMILAR_THRESHOLD = 100.0
UNUSUAL_THRESHOLD = 150.0

# ============================================================================
# STEP 1: LOAD DATA WITH ENHANCED COLUMNS
# ============================================================================

print("="*60)
print("STEP 1: Loading data with enhanced columns...")
print("="*60)

# Enhanced column set including your suggestions
required_columns = [
    'first',                    # User name
    'cc_num',                   # Credit card number (NEW)
    'trans_date_trans_time',    # Transaction timestamp
    'merchant',                 # Merchant name
    'category',                 # Transaction category
    'amt',                      # Amount
    'street',                   # Street address (NEW)
    'city',                     # City
    'state',                    # State
    'zip',                      # ZIP code (NEW)
    'is_fraud'                  # Fraud label
]

df_train = pd.read_csv(
    DATA_PATH,
    usecols=required_columns,
    parse_dates=['trans_date_trans_time']
)

print(f"✓ Data loaded: {df_train.shape[0]:,} transactions")
print(f"✓ Unique users: {df_train['first'].nunique()}")
print(f"✓ Unique credit cards: {df_train['cc_num'].nunique()}")
print(f"✓ Memory usage: {df_train.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================================
# STEP 2: LOAD EMBEDDING MODEL
# ============================================================================

print("\n" + "="*60)
print("STEP 2: Loading embedding model...")
print("="*60)

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
print(f"✓ Embedding model '{EMBEDDING_MODEL_NAME}' loaded")
print(f"✓ Embedding dimension: {embedding_model.get_sentence_embedding_dimension()}")

# ============================================================================
# STEP 3: ENHANCED HELPER FUNCTIONS
# ============================================================================

def create_transaction_text(row):
    """Create enhanced text representation with all location details"""
    return (
        f"${row['amt']:.2f} {row['merchant']} {row['category']} "
        f"{row['trans_date_trans_time'].strftime('%Y-%m-%d %H:%M')} "
        f"{row['street']} {row['city']} {row['state']} {row['zip']} "
        f"Card-{str(row['cc_num'])[-4:]}"  # Last 4 digits of card
    )

def assess_similarity(distance):
    """Assess similarity based on L2 distance"""
    if distance < VERY_SIMILAR_THRESHOLD:
        return "VERY_SIMILAR", "Closely matches typical behavior"
    elif distance < SIMILAR_THRESHOLD:
        return "SIMILAR", "Similar to past behavior with minor variations"
    elif distance < UNUSUAL_THRESHOLD:
        return "UNUSUAL", "Notable differences from typical behavior"
    else:
        return "VERY_UNUSUAL", "Highly unusual compared to historical patterns"

def check_location_anomaly(new_trans, historical_df):
    """Check for location-based anomalies using enhanced location data"""
    anomalies = []
    
    # Check ZIP code pattern
    common_zips = historical_df['zip'].value_counts().head(3).index.tolist()
    if new_trans['zip'] not in common_zips:
        anomalies.append(f"Unusual ZIP code: {new_trans['zip']} (common: {common_zips})")
    
    # Check city pattern
    common_cities = historical_df['city'].value_counts().head(3).index.tolist()
    if new_trans['city'] not in common_cities:
        anomalies.append(f"Unusual city: {new_trans['city']}")
    
    return anomalies

def check_card_anomaly(new_trans, historical_df):
    """Check for credit card anomalies"""
    anomalies = []
    
    # Check if card is commonly used by this user
    card_usage = historical_df['cc_num'].value_counts()
    if new_trans['cc_num'] not in card_usage.index:
        anomalies.append(f"New/rare credit card used: ...{str(new_trans['cc_num'])[-4:]}")
    
    return anomalies

def build_user_index(user_name):
    """Build FAISS index for a specific user with enhanced features"""
    
    print(f"\nBuilding index for user: {user_name}")
    
    # Get user's historical transactions
    user_df = df_train[df_train['first'] == user_name].copy()
    user_df = user_df.sort_values('trans_date_trans_time').reset_index(drop=True)
    
    if len(user_df) == 0:
        print(f"✗ No historical data found for user '{user_name}'")
        return None, None
    
    print(f"  → Found {len(user_df)} historical transactions")
    print(f"  → Unique cards: {user_df['cc_num'].nunique()}")
    print(f"  → Unique locations: {user_df['city'].nunique()} cities, {user_df['zip'].nunique()} ZIPs")
    
    # Create text representations
    transaction_texts = [create_transaction_text(row) for _, row in user_df.iterrows()]
    
    # Generate embeddings
    print(f"  → Generating embeddings...")
    embeddings = embedding_model.encode(
        transaction_texts,
        batch_size=32,
        show_progress_bar=False
    )
    
    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype('float32'))
    
    print(f"  ✓ FAISS index built: {index.ntotal} vectors")
    
    # Keep enhanced columns for retrieval
    historical_data = user_df[[
        'amt', 'merchant', 'category', 'trans_date_trans_time',
        'street', 'city', 'state', 'zip', 'cc_num', 'is_fraud'
    ]].copy()
    
    # Clean up
    del transaction_texts, embeddings
    
    return index, historical_data

def create_llm_prompt(new_transaction, similar_transactions, similarity_assessment, 
                     closest_distance, location_anomalies, card_anomalies):
    """Create enhanced prompt with location and card anomaly information"""
    
    prompt = f"""Fraud Detection Analysis:

NEW TRANSACTION:
${new_transaction['amt']:.2f} at {new_transaction['merchant']} ({new_transaction['category']})
{new_transaction['trans_date_trans_time'].strftime('%Y-%m-%d %H:%M')}
Location: {new_transaction['street']}, {new_transaction['city']}, {new_transaction['state']} {new_transaction['zip']}
Card: ...{str(new_transaction['cc_num'])[-4:]}

SIMILAR HISTORICAL TRANSACTIONS:
"""
    
    for idx, (_, row) in enumerate(similar_transactions.iterrows(), 1):
        prompt += (f"{idx}. ${row['amt']:.2f} {row['merchant']} ({row['category']}) "
                  f"{row['trans_date_trans_time'].strftime('%m/%d %H:%M')} "
                  f"{row['city']}, {row['state']} {row['zip']} "
                  f"Card:...{str(row['cc_num'])[-4:]} - Fraud:{row['is_fraud']}\n")
    
    prompt += f"\nSIMILARITY: {similarity_assessment} (Distance: {closest_distance:.1f})\n"
    
    # Add anomaly information
    if location_anomalies:
        prompt += "\nLOCATION ANOMALIES:\n"
        for anomaly in location_anomalies:
            prompt += f"- {anomaly}\n"
    
    if card_anomalies:
        prompt += "\nCARD ANOMALIES:\n"
        for anomaly in card_anomalies:
            prompt += f"- {anomaly}\n"
    
    prompt += """
Analyze if this new transaction is fraud. Consider:
- Amount pattern
- Merchant/category pattern  
- Location pattern (city, ZIP, address)
- Card usage pattern
- Time pattern

Respond with:
DECISION: GRANT or DENY
REASON: Brief explanation

Your response:"""
    
    return prompt

# ============================================================================
# STEP 4: ENHANCED FRAUD DETECTION FUNCTION
# ============================================================================

def detect_fraud_enhanced(user_name, new_transaction_dict, use_llm=True):
    """
    Enhanced fraud detection with location and card analysis
    
    Args:
        user_name: User identifier
        new_transaction_dict: Dictionary with transaction details (must include all columns)
        use_llm: Whether to use LLM for borderline cases
    
    Returns:
        decision (str): "GRANT" or "DENY"
        confidence (str): "High", "Medium", or "Low"
        reason (str): Explanation for the decision
        details (dict): Additional analysis details
    """
    
    print("\n" + "="*60)
    print(f"ENHANCED FRAUD DETECTION FOR USER: {user_name}")
    print("="*60)
    
    # Build user's index
    index, historical_data = build_user_index(user_name)
    
    if index is None:
        return "DENY", "Low", "No historical data available", {}
    
    # Create new transaction text with enhanced features
    new_text = create_transaction_text(pd.Series(new_transaction_dict))
    
    print(f"\nNew Transaction: {new_text}")
    
    # Check for anomalies
    location_anomalies = check_location_anomaly(new_transaction_dict, historical_data)
    card_anomalies = check_card_anomaly(new_transaction_dict, historical_data)
    
    if location_anomalies:
        print("\n⚠️  Location Anomalies:")
        for anomaly in location_anomalies:
            print(f"  → {anomaly}")
    
    if card_anomalies:
        print("\n⚠️  Card Anomalies:")
        for anomaly in card_anomalies:
            print(f"  → {anomaly}")
    
    # Generate embedding for new transaction
    new_embedding = embedding_model.encode([new_text])
    
    # Search FAISS index
    k = 5
    distances, indices = index.search(new_embedding.astype('float32'), k)
    
    # Get similar transactions
    similar_transactions = historical_data.iloc[indices[0]]
    closest_distance = distances[0][0]
    
    # Assess similarity
    similarity_assessment, similarity_note = assess_similarity(closest_distance)
    
    print(f"\nSimilarity Analysis:")
    print(f"  → Assessment: {similarity_assessment}")
    print(f"  → Closest Distance: {closest_distance:.2f}")
    print(f"  → Note: {similarity_note}")
    
    # Check fraud in history
    fraud_in_history = similar_transactions['is_fraud'].sum()
    print(f"  → Fraud in top {k} similar: {fraud_in_history}/{k}")
    
    # Quick decision for clear cases
    if similarity_assessment == "VERY_SIMILAR" and not (location_anomalies or card_anomalies):
        if fraud_in_history > 0:
            decision = "DENY"
            confidence = "High"
            reason = f"Very similar to {fraud_in_history} past fraudulent transaction(s)"
        else:
            decision = "GRANT"
            confidence = "High"
            reason = "Very similar to normal historical behavior"
        
        details = {
            'similarity': similarity_assessment,
            'distance': closest_distance,
            'fraud_in_history': int(fraud_in_history),
            'location_anomalies': location_anomalies,
            'card_anomalies': card_anomalies,
            'method': 'similarity_based'
        }
        
        return decision, confidence, reason, details
    
    elif similarity_assessment == "VERY_UNUSUAL" or len(location_anomalies) >= 2 or card_anomalies:
        decision = "DENY"
        confidence = "High"
        reason = "Transaction is highly unusual"
        if location_anomalies:
            reason += f" (Location: {len(location_anomalies)} anomalies)"
        if card_anomalies:
            reason += " (Card anomaly detected)"
        
        details = {
            'similarity': similarity_assessment,
            'distance': closest_distance,
            'fraud_in_history': int(fraud_in_history),
            'location_anomalies': location_anomalies,
            'card_anomalies': card_anomalies,
            'method': 'anomaly_detection'
        }
        
        return decision, confidence, reason, details
    
    # For borderline cases, use LLM
    if use_llm and similarity_assessment in ["SIMILAR", "UNUSUAL"]:
        print("\n  → Using LLM for borderline case analysis...")
        
        try:
            # Create enhanced prompt
            prompt = create_llm_prompt(
                new_transaction_dict,
                similar_transactions,
                similarity_assessment,
                closest_distance,
                location_anomalies,
                card_anomalies
            )
            
            # Load LLM
            print("  → Loading LLM...")
            tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                LLM_MODEL_NAME,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
            
            inputs = tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024
            ).to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id
                )
            
            llm_response = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            print(f"  ✓ LLM Response:\n{llm_response}")
            
            # Parse LLM decision
            response_lower = llm_response.lower()
            
            if "grant" in response_lower and "deny" not in response_lower:
                decision = "GRANT"
                confidence = "Medium"
            elif "deny" in response_lower:
                decision = "DENY"
                confidence = "Medium"
            else:
                decision = "DENY" if (similarity_assessment == "UNUSUAL" or location_anomalies) else "GRANT"
                confidence = "Low"
            
            reason = llm_response[:200]
            
            # Cleanup
            del model, tokenizer, inputs, outputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            details = {
                'similarity': similarity_assessment,
                'distance': closest_distance,
                'fraud_in_history': int(fraud_in_history),
                'location_anomalies': location_anomalies,
                'card_anomalies': card_anomalies,
                'method': 'llm_analysis',
                'llm_response': llm_response
            }
            
            return decision, confidence, reason, details
            
        except Exception as e:
            print(f"  ✗ LLM Error: {e}")
            print("  → Falling back to similarity-based decision")
    
    # Fallback decision
    if similarity_assessment == "UNUSUAL" or fraud_in_history > 2 or location_anomalies:
        decision = "DENY"
        confidence = "Medium"
        reason = f"Unusual pattern detected"
    else:
        decision = "GRANT"
        confidence = "Medium"
        reason = "Moderately similar to normal behavior"
    
    details = {
        'similarity': similarity_assessment,
        'distance': closest_distance,
        'fraud_in_history': int(fraud_in_history),
        'location_anomalies': location_anomalies,
        'card_anomalies': card_anomalies,
        'method': 'fallback_similarity'
    }
    
    return decision, confidence, reason, details

# ============================================================================
# STEP 5: EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("EXAMPLE: Testing Enhanced Fraud Detection")
    print("="*60)
    
    import random
    
    # Get a random user
    sample_user = df_train['first'].sample(1).iloc[0]
    user_transactions = df_train[df_train['first'] == sample_user]
    
    if len(user_transactions) > 0:
        sample_transaction = user_transactions.sample(1).iloc[0]
        
        # Create new transaction dictionary with all enhanced fields
        new_transaction = {
            'first': sample_transaction['first'],
            'cc_num': sample_transaction['cc_num'],
            'amt': sample_transaction['amt'],
            'merchant': sample_transaction['merchant'],
            'category': sample_transaction['category'],
            'trans_date_trans_time': sample_transaction['trans_date_trans_time'],
            'street': sample_transaction['street'],
            'city': sample_transaction['city'],
            'state': sample_transaction['state'],
            'zip': sample_transaction['zip']
        }
        
        print(f"\nTesting with user: {sample_user}")
        print(f"Transaction: ${new_transaction['amt']:.2f} at {new_transaction['merchant']}")
        print(f"Location: {new_transaction['city']}, {new_transaction['state']} {new_transaction['zip']}")
        print(f"Card: ...{str(new_transaction['cc_num'])[-4:]}")
        
        # Run fraud detection
        decision, confidence, reason, details = detect_fraud_enhanced(
            sample_user,
            new_transaction,
            use_llm=True
        )
        
        # Display results
        print("\n" + "="*60)
        print("FINAL DECISION")
        print("="*60)
        print(f"Decision: {decision}")
        print(f"Confidence: {confidence}")
        print(f"Reason: {reason}")
        print(f"\nDetails:")
        for key, value in details.items():
            if key not in ['llm_response', 'location_anomalies', 'card_anomalies']:
                print(f"  → {key}: {value}")
        if details.get('location_anomalies'):
            print(f"  → location_anomalies: {len(details['location_anomalies'])} detected")
        if details.get('card_anomalies'):
            print(f"  → card_anomalies: {len(details['card_anomalies'])} detected")
        print("="*60)
        
        print(f"\nActual fraud status: {'FRAUD' if sample_transaction['is_fraud'] == 1 else 'LEGITIMATE'}")
    
    else:
        print("No transactions found for testing")

print("\n✓ Enhanced fraud detection system ready")
print("✓ Now tracking: location (street, city, state, ZIP) and credit card patterns")