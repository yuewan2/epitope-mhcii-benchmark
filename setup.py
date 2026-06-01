import os
from setuptools import setup, find_packages

long_description = '''Repository for Datasets of Multi-scale Antigen MHC-II Presentation'''

setup(
    name='epibind',
    version='0.0.1',
    author='anonymouse',
    author_email='xxx@xxx.com',
    py_modules=['epibind'],
    description='Peptide MHC-II Binding',
    long_description=long_description,
    long_description_content_type='text/markdown',
    license='MIT',
    packages=find_packages()
)
