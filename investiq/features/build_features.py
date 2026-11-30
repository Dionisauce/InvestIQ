from investiq.features.indicators import calculate_adx, calculate_macd, calculate_rsi


def add_indicators(df_stock):
    df_stock = calculate_rsi(df_stock, interval="days")
    df_stock = calculate_rsi(df_stock, interval="hours")

    df_stock = calculate_macd(df_stock, interval="days")
    df_stock = calculate_macd(df_stock, interval="hours")

    df_stock = calculate_adx(df_stock, interval="days")
    df_stock = calculate_adx(df_stock, interval="hours")

    return df_stock
