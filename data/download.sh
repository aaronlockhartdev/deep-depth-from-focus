#!/bin/bash

SCRIPT_DIR=$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)

download () {
  filename="$SCRIPT_DIR/$(basename $1)"
  echo $filename
  if [ ! -f "$filename" ]; then
    curl -Lo $filename $1
  fi
}

download "https://vision.in.tum.de/webarchive/hazirbas/ddff12scene/ddff-dataset-trainval.h5"
download "https://vision.in.tum.de/webarchive/hazirbas/ddff12scene/ddff-dataset-test.h5"
download "https://vision.in.tum.de/webarchive/hazirbas/ddff12scene/lightfield.tar.gz"
download "https://vision.in.tum.de/webarchive/hazirbas/ddff12scene/depthregistered.tar.gz"

cd -P $SCRIPT_DIR
for file in *.tar.gz; do
  tar -zxf "$file"
done
