from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import sessionmaker
import pandas as pd


def __database_connect(db_name, db_user, db_pass, db_host="localhost", db_port=3306):
    """Creates a SQLAlchemy session connected to the MySQL database.

    Parameters
    ----------
    db_name : str
        Database name.
    db_user : str
        Database user.
    db_pass : str
        Database password.
    db_host : str, optional
        Database host, by default "localhost".
    db_port : int, optional
        Database port, by default 3306.

    Returns
    -------
    sqlalchemy.orm.Session
        Active database session.
    """
    engine = __database_create_engine(db_name, db_user, db_pass, db_host=db_host, db_port=db_port)
    Session = sessionmaker(bind=engine, autoflush=False)
    return Session()


def __database_create_engine(db_name, db_user, db_pass, db_host="localhost", db_port=3306):
    """Creates a SQLAlchemy engine for the MySQL database.

    Uses ``URL.create`` so passwords containing special characters are safely
    encoded and redacted from engine representations.

    Parameters
    ----------
    db_name : str
        Database name.
    db_user : str
        Database user.
    db_pass : str
        Database password.
    db_host : str, optional
        Database host, by default "localhost".
    db_port : int, optional
        Database port, by default 3306.

    Returns
    -------
    sqlalchemy.engine.Engine
        Configured engine connected via pymysql.
    """
    url = URL.create(
        drivername="mysql+pymysql",
        username=db_user,
        password=db_pass,
        host=db_host,
        port=int(db_port),
        database=db_name,
        query={"charset": "utf8mb4"},
    )
    return create_engine(url)


def database_insert(data, db_name, db_user, db_pass, db_table_name, db_host="localhost", db_port=3306):
    """Inserts a DataFrame into a MySQL table.

    Parameters
    ----------
    data : pd.DataFrame
        Data to insert.
    db_name : str
        Database name.
    db_user : str
        Database user.
    db_pass : str
        Database password.
    db_table_name : str
        Target table name.
    db_host : str, optional
        Database host, by default "localhost".
    db_port : int, optional
        Database port, by default 3306.

    Returns
    -------
    None
    """
    engine = __database_create_engine(db_name, db_user, db_pass, db_host=db_host, db_port=db_port)
    data.to_sql(db_table_name, con=engine, if_exists="append", index=False)


def database_read_table(db_name, db_user, db_pass, db_table_name, db_host="localhost", db_port=3306):
    """Reads an entire MySQL table into a DataFrame.

    Parameters
    ----------
    db_name : str
        Database name.
    db_user : str
        Database user.
    db_pass : str
        Database password.
    db_table_name : str
        Table to read.
    db_host : str, optional
        Database host, by default "localhost".
    db_port : int, optional
        Database port, by default 3306.

    Returns
    -------
    pd.DataFrame
        Full table contents.
    """
    engine = __database_create_engine(db_name, db_user, db_pass, db_host=db_host, db_port=db_port)
    return pd.read_sql_table(db_table_name, engine)