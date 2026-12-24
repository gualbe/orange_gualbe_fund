#!/bin/sh
# Huella de los paquetes de las dos apps de Orange y del Python de usuario, para comprobar que
# el motor no los toca. Uso: assets/medir_apps.sh > antes.txt; …; assets/medir_apps.sh > despues.txt
# Se cuentan nombre, tamaño y fecha de cada fichero, sin los .pyc, que los escribe el propio uso.
for app in Orange Orange-Gualbe; do
    py="/Applications/$app.app/Contents/MacOS/python"
    [ -x "$py" ] || continue
    echo "== $app"
    PYTHONNOUSERSITE=1 "$py" -m pip --disable-pip-version-check freeze --all | shasum -a 256
    PYTHONNOUSERSITE=1 "$py" -m pip --disable-pip-version-check freeze --all | wc -l
    find "/Applications/$app.app/" -type f ! -name "*.pyc" -exec stat -f "%N %z %m" {} + \
        | LC_ALL=C sort | shasum -a 256
done
echo "== ~/Library/Python"
find "$HOME/Library/Python" -type f ! -name "*.pyc" -exec stat -f "%N %z %m" {} + 2>/dev/null \
    | LC_ALL=C sort | shasum -a 256
ls -d "$HOME/Library/Application Support/orange_gualbe_fund" "$HOME/.config/orange_gualbe_fund" 2>&1
