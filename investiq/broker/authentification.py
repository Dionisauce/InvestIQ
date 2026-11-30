from dotenv import find_dotenv

from investiq.settings import Settings


def load_token():
    """
    Read the Alpaca key pair through Settings (APCA_API_KEY_ID / APCA_API_SECRET_KEY, or the
    legacy API_KEY / SECRET_KEY), from the environment or the nearest .env.
    :return: API_KEY, SECRET_KEY (None when unset)
    """
    # find .env automagically by walking up directories until it's found
    settings = Settings(_env_file=find_dotenv() or None)

    key = settings.api_key_id.get_secret_value() if settings.api_key_id else None
    secret = settings.api_secret_key.get_secret_value() if settings.api_secret_key else None
    return key, secret
