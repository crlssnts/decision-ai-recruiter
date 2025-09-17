#!/usr/bin/env python3
"""
Teste de configuração do ambiente Decision AI Recruiter
Verifica se todas as dependências estão instaladas corretamente
"""

import sys
import importlib.util
import os

def test_python_version():
    """Testa se a versão do Python é compatível"""
    print("Testando versão do Python...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"   OK: Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ERRO: Python {version.major}.{version.minor}.{version.micro} - Requer 3.8+")
        return False

def check_package(package_name):
    """Testa se um pacote está instalado"""
    try:
        spec = importlib.util.find_spec(package_name)
        if spec is not None:
            print(f"   OK: {package_name}")
            return True
        else:
            print(f"   ERRO: {package_name} - Não encontrado")
            return False
    except Exception as e:
        print(f"   ERRO: {package_name} - {e}")
        return False

def test_project_structure():
    """Verifica se a estrutura do projeto está correta"""
    print("\nVerificando estrutura do projeto...")
    required_dirs = ["app", "src", "tests", "data", "notebooks", "config"]
    
    results = []
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"   OK: {dir_name}/")
            results.append(True)
        else:
            print(f"   ERRO: {dir_name}/ - Diretório não encontrado")
            results.append(False)
    
    return all(results)

def main():
    """Função principal do teste"""
    print("DECISION AI RECRUITER - TESTE DE CONFIGURAÇÃO")
    print("=" * 55)
    
    # Teste Python
    python_ok = test_python_version()
    
    # Teste pacotes essenciais
    print("\nTestando pacotes essenciais...")
    packages = ["pandas", "numpy", "sklearn", "fastapi", "streamlit", "plotly"]
    
    package_results = []
    for package in packages:
        package_results.append(check_package(package))
    
    # Teste estrutura
    structure_ok = test_project_structure()
    
    # Resultado final
    print("\n" + "=" * 55)
    if python_ok and all(package_results) and structure_ok:
        print("STATUS: CONFIGURAÇÃO COMPLETA - AMBIENTE PRONTO")
        print("PRÓXIMO PASSO: Análise dos dados da Decision")
    else:
        print("STATUS: PROBLEMAS ENCONTRADOS")
        print("AÇÃO: Verificar itens marcados como ERRO")

    return python_ok and all(package_results) and structure_ok

if __name__ == "__main__":
    main()