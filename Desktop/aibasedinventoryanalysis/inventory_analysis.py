import argparse
import sys
from datetime import datetime

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LinearRegression
except ImportError:
    LinearRegression = None


def load_inventory(file_path):
    df = pd.read_csv(file_path)
    normalized = {
        'date': None,
        'product': None,
        'stock': None,
        'sold': None,
        'price': None,
    }

    lower_cols = {c.lower().strip(): c for c in df.columns}

    for key in normalized:
        # map common names
        candidates = [key, key + '_qty', key + '_quantity', 'item', 'item_name', 'product_name']
        for cand in candidates:
            if cand in lower_cols:
                normalized[key] = lower_cols[cand]
                break

    missing = [k for k, v in normalized.items() if v is None]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {', '.join(missing)}")

    df = df.rename(columns={
        normalized['date']: 'date',
        normalized['product']: 'product',
        normalized['stock']: 'stock',
        normalized['sold']: 'sold',
        normalized['price']: 'price',
    })

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    if df['date'].isna().any():
        raise ValueError("Invalid date values found in 'date' column")

    for c in ['stock', 'sold', 'price']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        if df[c].isna().any():
            raise ValueError(f"Invalid numeric values found in '{c}' column")

    return df


def basic_analysis(df, low_stock_threshold=10):
    grouped = df.groupby('product', as_index=False).agg(
        total_sold=('sold', 'sum'),
        total_stock=('stock', 'last'),
        total_revenue=('price', lambda s: (s * df.loc[s.index, 'sold']).sum()),
    )

    best_selling = grouped.loc[grouped['total_sold'].idxmax()]
    least_selling = grouped.loc[grouped['total_sold'].idxmin()]
    total_revenue = (df['sold'] * df['price']).sum()

    low_stock = grouped[grouped['total_stock'] <= low_stock_threshold]

    return {
        'best_selling': best_selling.to_dict(),
        'least_selling': least_selling.to_dict(),
        'total_revenue': float(total_revenue),
        'low_stock_items': low_stock.to_dict('records'),
    }


def advanced_analysis(df, dead_stock_sales_threshold=5):
    grouped = df.groupby('product', as_index=False).agg(
        total_sold=('sold', 'sum'),
        total_stock=('stock', 'last'),
        last_date=('date', 'max'),
    )

    dead_stock = grouped[grouped['total_sold'] <= dead_stock_sales_threshold]

    summary = df.groupby('product', as_index=False).agg(
        total_stock=('stock', 'last'),
        total_sold=('sold', 'sum'),
        total_revenue=('sold', lambda s: (s * df.loc[s.index, 'price']).sum()),
        average_price=('price', 'mean'),
        entries=('date', 'count'),
    )

    volatility = calculate_volatility(df)
    summary['volatility'] = summary['product'].map(lambda p: volatility.get(p, {}).get('volatility', 'unknown'))
    summary['sales_std'] = summary['product'].map(lambda p: volatility.get(p, {}).get('std', None))

    ranking = summary.sort_values('total_sold', ascending=False)

    dependencies = product_dependencies(df)

    return {
        'dead_stock': dead_stock.to_dict('records'),
        'product_summary': summary.to_dict('records'),
        'ranking': ranking.to_dict('records'),
        'dependencies': dependencies,
    }


def predict_demand(df, forecast_days=30):
    if LinearRegression is None:
        raise RuntimeError("scikit-learn is required for AI prediction. Install it in your venv with 'pip install scikit-learn'.")

    df = df.sort_values(['product', 'date'])
    products = []

    for product, prod_df in df.groupby('product'):
        if prod_df.shape[0] < 2:
            products.append({
                'product': product,
                'predicted_demand_next_period': None,
                'reason': 'not enough history',
                'recommendation': 'collect more data',
                'current_stock': float(prod_df['stock'].iloc[-1]) if not prod_df.empty else None,
                'difference': None,
                'slope': None,
                'trend': None,
                'restock_qty': None,
                'pricing_suggestion': None,
                'risk_level': None,
                'confidence': None,
                'warning': "",
            })
            continue

        x = (prod_df['date'] - prod_df['date'].min()).dt.days.values.reshape(-1, 1)
        y = prod_df['sold'].values

        model = LinearRegression().fit(x, y)
        slope = model.coef_[0]
        r2 = model.score(x, y)
        confidence = r2 * 100  # as percentage
        next_day = np.array([[x.max() + forecast_days]])
        prediction = model.predict(next_day)[0]
        prediction = max(0.0, prediction)

        current_stock = prod_df['stock'].iloc[-1]
        diff = prediction - current_stock

        if diff > current_stock * 0.1:
            recommendation = f"restock (need about {diff:.1f} more units)"
        elif diff < -current_stock * 0.2:
            recommendation = f"consider reducing stock (forecast lower by {-diff:.1f} units)"
        else:
            recommendation = "stock level reasonable"

        trend = 'increasing' if slope > 0.1 else 'decreasing' if slope < -0.1 else 'stable'
        warning = "Demand dropping, monitor closely" if trend == 'decreasing' else ""

        products.append({
            'product': product,
            'predicted_demand_next_period': float(prediction),
            'current_stock': float(current_stock),
            'difference': float(diff),
            'recommendation': recommendation,
            'slope': slope,
            'trend': trend,
            'restock_qty': float(max(0, diff)),
            'pricing_suggestion': "increase price" if diff > 0 else "apply discount",
            'risk_level': 'high' if abs(diff) > current_stock * 0.5 else 'medium' if abs(diff) > current_stock * 0.2 else 'low',
            'confidence': float(confidence),
            'warning': warning,
        })

    return products


def calculate_volatility(df):
    grouped = df.groupby('product')['sold'].agg(['std', 'mean', 'count'])

    def classify(row):
        if row['count'] < 2:
            return 'insufficient data'
        coeff_var = row['std'] / row['mean'] if row['mean'] > 0 else 0
        if coeff_var < 0.2:
            return 'stable'
        elif coeff_var < 0.5:
            return 'moderate'
        else:
            return 'high'

    grouped['volatility'] = grouped.apply(classify, axis=1)
    return grouped[['std', 'volatility']].to_dict('index')


def product_dependencies(df):
    pivot = df.pivot_table(index='date', columns='product', values='sold', fill_value=0)
    corr_matrix = pivot.corr()
    dependencies = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            prod1 = corr_matrix.columns[i]
            prod2 = corr_matrix.columns[j]
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.5:  # strong correlation
                strength = 'strong' if abs(corr_val) > 0.7 else 'moderate'
                direction = 'positive' if corr_val > 0 else 'negative'
                dependencies.append({
                    'product1': prod1,
                    'product2': prod2,
                    'correlation': corr_val,
                    'strength': strength,
                    'direction': direction
                })
    return dependencies


def simulate_inventory_change(df, product, stock_change):
    prod_df = df[df['product'] == product]
    if prod_df.empty:
        return "Product not found"
    current_stock = prod_df['stock'].iloc[-1]
    new_stock = current_stock + stock_change
    avg_price = prod_df['price'].mean()
    cost_per_unit = avg_price * 0.5  # assume cost is 50% of price
    current_sold = prod_df['sold'].sum()
    current_revenue = current_sold * avg_price
    current_cost = current_sold * cost_per_unit
    current_profit = current_revenue - current_cost
    # Simulate: assume sold proportional to stock, but cap at new_stock
    simulated_sold = min(current_sold * (new_stock / current_stock) if current_stock > 0 else current_sold, new_stock)
    simulated_revenue = simulated_sold * avg_price
    simulated_cost = simulated_sold * cost_per_unit
    simulated_profit = simulated_revenue - simulated_cost
    return {
        'current_stock': current_stock,
        'new_stock': new_stock,
        'current_profit': current_profit,
        'simulated_profit': simulated_profit,
        'profit_change': simulated_profit - current_profit
    }


def calculate_health_score(products):
    scores = []
    for p in products:
        if p.get('predicted_demand_next_period') is None:
            continue
        pred = p['predicted_demand_next_period']
        curr = p['current_stock']
        diff = abs(p['difference'])
        match_score = 1 - diff / max(pred, curr, 1)
        trend = p.get('trend', 'unknown')
        trend_score = 1 if trend == 'stable' else 0.7 if trend == 'increasing' else 0.5
        score = (match_score + trend_score) / 2 * 100
        scores.append(score)
    return sum(scores) / len(scores) if scores else 0


def generate_smart_insights(basic, advanced, prediction, dependencies):
    insights = []
    insights.append(f"Total revenue: ${basic['total_revenue']:.2f}")
    insights.append(f"Best seller: {basic['best_selling']['product']}")
    if advanced['dead_stock']:
        insights.append(f"Dead stock: {', '.join([d['product'] for d in advanced['dead_stock']])}")
    for p in prediction:
        if p.get('predicted_demand_next_period'):
            prod = p['product']
            trend = p.get('trend', 'stable')
            vol = next((s.get('volatility', 'unknown') for s in advanced['product_summary'] if s['product'] == prod), 'unknown')
            insights.append(f"{prod}: {trend} trend, {vol} volatility")
            if p.get('warning'):
                insights.append(f"Warning for {prod}: {p['warning']}")
    for dep in dependencies:
        insights.append(f"{dep['product1']} and {dep['product2']} have {dep['strength']} {dep['direction']} correlation")
    return '. '.join(insights)


def print_report(file_path):
    print(f"\nAI Inventory Analysis Report - {file_path}\n")
    print("Loading data...")
    df = load_inventory(file_path)

    print("Performing basic analysis...")
    basic = basic_analysis(df)
    print("Performing advanced analysis...")
    advanced = advanced_analysis(df)

    print("Performing AI-based prediction...\n")
    prediction = predict_demand(df)

    print("=== Basic Analysis ===")
    print(f"Total revenue: {basic['total_revenue']:.2f}")
    print(f"Best-selling product: {basic['best_selling']['product']} (sold {basic['best_selling']['total_sold']})")
    print(f"Least-selling product: {basic['least_selling']['product']} (sold {basic['least_selling']['total_sold']})")
    if basic['low_stock_items']:
        print("Low-stock products:")
        for item in basic['low_stock_items']:
            print(f"  - {item['product']}: stock {item['total_stock']}")
    else:
        print("No low-stock products (threshold set to 10)")

    print("\n=== Advanced Analysis ===")
    if advanced['dead_stock']:
        print("Dead stock detected:")
        for item in advanced['dead_stock']:
            print(f"  - {item['product']}: total_sold {item['total_sold']}")
    else:
        print("No dead stock found (threshold <= 5 total sold)")

    print("\nProduct Summary:")
    print(f"{'Product':30} {'Stock':>7} {'Sold':>7} {'Revenue':>10} {'AvgPrice':>9} {'Entries':>8} {'Volatility':>10}")
    for p in advanced['product_summary']:
        vol = p.get('volatility', 'n/a')
        print(f"{p['product'][:30]:30} {p['total_stock']:7.0f} {p['total_sold']:7.0f} {p['total_revenue']:10.2f} {p['average_price']:9.2f} {p['entries']:8d} {vol:>10}")

    if advanced.get('dependencies'):
        print("\nProduct Dependencies:")
        for dep in advanced['dependencies']:
            print(f"  {dep['product1']} and {dep['product2']}: {dep['strength']} {dep['direction']} correlation ({dep['correlation']:.2f})")

    print("\n=== AI Demand Prediction ===")
    print(f"{'Product':30} {'PredDemand':>10} {'CurrStock':>10} {'Diff':>10} {'Action':>30}")
    for p in prediction:
        if p['predicted_demand_next_period'] is None:
            print(f"{p['product'][:30]:30} {'n/a':>10} {p['current_stock'] if p.get('current_stock') is not None else 'n/a':>10} {'n/a':>10} {p['reason']:>30}")
        else:
            print(f"{p['product'][:30]:30} {p['predicted_demand_next_period']:10.2f} {p['current_stock']:10.2f} {p['difference']:10.2f} {p['recommendation']:>30}")


def print_basic(results):
    print("\n=== Basic Analysis ===")
    print(f"Total revenue: {results['total_revenue']:.2f}")
    print(f"Best-selling product: {results['best_selling']['product']} (sold {results['best_selling']['total_sold']})")
    print(f"Least-selling product: {results['least_selling']['product']} (sold {results['least_selling']['total_sold']})")
    if results['low_stock_items']:
        print("Low-stock products:")
        for item in results['low_stock_items']:
            print(f"  - {item['product']}: stock {item['total_stock']}")
    else:
        print("No low-stock products (threshold set to 10)")


def print_advanced(results):
    print("\n=== Advanced Analysis ===")
    if results['dead_stock']:
        print("Dead stock detected:")
        for item in results['dead_stock']:
            print(f"  - {item['product']}: total_sold {item['total_sold']}")
    else:
        print("No dead stock found (threshold <= 5 total sold)")

    print("\nProduct Summary:")
    print(f"{'Product':30} {'Stock':>7} {'Sold':>7} {'Revenue':>10} {'AvgPrice':>9} {'Entries':>8} {'Volatility':>10}")
    for p in results['product_summary']:
        vol = p.get('volatility', 'n/a')
        print(f"{p['product'][:30]:30} {p['total_stock']:7.0f} {p['total_sold']:7.0f} {p['total_revenue']:10.2f} {p['average_price']:9.2f} {p['entries']:8d} {vol:>10}")

    print("\nProduct Ranking by Total Sales:")
    for i, p in enumerate(results['ranking'], 1):
        print(f"{i}. {p['product']} - {p['total_sold']} sold")

    if results.get('dependencies'):
        print("\nProduct Dependencies:")
        for dep in results['dependencies']:
            print(f"  {dep['product1']} and {dep['product2']}: {dep['strength']} {dep['direction']} correlation ({dep['correlation']:.2f})")


def print_prediction(results):
    print("\n=== AI Demand Prediction ===")
    health = calculate_health_score(results)
    print(f"Overall Inventory Health Score: {health:.1f}/100")
    print(f"{'Product':30} {'PredDemand':>10} {'CurrStock':>10} {'Diff':>10} {'Restock':>10} {'Pricing':>15} {'Trend':>10} {'Risk':>10} {'Conf%':>6} {'Warning':>20} {'Action':>30}")
    for p in results:
        if p['predicted_demand_next_period'] is None:
            print(f"{p['product'][:30]:30} {'n/a':>10} {p['current_stock'] if p.get('current_stock') is not None else 'n/a':>10} {'n/a':>10} {'n/a':>10} {'n/a':>15} {'n/a':>10} {'n/a':>10} {'n/a':>6} {'n/a':>20} {p['reason']:>30}")
        else:
            restock = p.get('restock_qty', 0)
            pricing = p.get('pricing_suggestion', 'n/a')
            trend = p.get('trend', 'n/a')
            risk = p.get('risk_level', 'n/a')
            conf = p.get('confidence')
            conf_str = f"{conf:>6.1f}" if conf is not None else 'n/a'
            warning = p.get('warning', '')
            action = p.get('recommendation', '')
            print(f"{p['product'][:30]:30} {p['predicted_demand_next_period']:10.2f} {p['current_stock']:10.2f} {p['difference']:10.2f} {restock:10.1f} {pricing:>15} {trend:>10} {risk:>10} {conf_str:>6} {warning:>20} {action:>30}")


def main():
    parser = argparse.ArgumentParser(description='AI Inventory Analysis System')
    parser.add_argument('csv_file', nargs='?', type=str, help='Path to inventory CSV file')
    parser.add_argument('--delete', action='store_true', help='Delete the CSV file and exit')
    args = parser.parse_args()

    if args.delete:
        file_path = args.csv_file
        if not file_path:
            print('No file path provided for delete.', file=sys.stderr)
            sys.exit(1)
        import os
        if not os.path.isfile(file_path):
            print(f"Error: file not found: {file_path}", file=sys.stderr)
            sys.exit(1)
        try:
            os.remove(file_path)
            print(f"Deleted CSV file: {file_path}")
            sys.exit(0)
        except Exception as e:
            print(f"Error deleting file: {e}", file=sys.stderr)
            sys.exit(1)

    df = None
    if args.csv_file:
        try:
            df = load_inventory(args.csv_file)
            print("Data loaded from command line argument.")
        except Exception as e:
            print(f"Error loading data: {e}")
            df = None

    while True:
        print("\nMenu:")
        print("1. Load Data")
        print("2. Basic Analysis")
        print("3. Advanced Analysis")
        print("4. AI Prediction")
        print("5. View Smart Insights")
        print("6. Inventory Simulation")
        print("7. Exit")
        choice = input("Choose an option: ").strip()
        if choice == '1':
            file_path = input('Enter the path to your inventory CSV file: ').strip()
            if file_path:
                try:
                    df = load_inventory(file_path)
                    print("Data loaded successfully.")
                except Exception as e:
                    print(f"Error loading data: {e}")
            else:
                print("No path provided.")
        elif choice == '2':
            if df is None:
                print("Load data first.")
            else:
                basic = basic_analysis(df)
                print_basic(basic)
        elif choice == '3':
            if df is None:
                print("Load data first.")
            else:
                advanced = advanced_analysis(df)
                print_advanced(advanced)
        elif choice == '4':
            if df is None:
                print("Load data first.")
            else:
                prediction = predict_demand(df)
                print_prediction(prediction)
        elif choice == '5':
            if df is None:
                print("Load data first.")
            else:
                basic = basic_analysis(df)
                advanced = advanced_analysis(df)
                prediction = predict_demand(df)
                dependencies = advanced.get('dependencies', [])
                insights = generate_smart_insights(basic, advanced, prediction, dependencies)
                print("\n=== Smart Auto Insights ===")
                print(insights)
        elif choice == '6':
            if df is None:
                print("Load data first.")
            else:
                product = input("Enter product name: ").strip()
                try:
                    change = float(input("Enter stock change (positive to increase, negative to decrease): "))
                    sim = simulate_inventory_change(df, product, change)
                    if isinstance(sim, str):
                        print(sim)
                    else:
                        print(f"Current stock: {sim['current_stock']}")
                        print(f"New stock: {sim['new_stock']}")
                        print(f"Current profit: ${sim['current_profit']:.2f}")
                        print(f"Simulated profit: ${sim['simulated_profit']:.2f}")
                        print(f"Profit change: ${sim['profit_change']:.2f}")
                except ValueError:
                    print("Invalid input.")
        elif choice == '7':
            break
        else:
            print("Invalid choice.")


if __name__ == '__main__':
    main()
