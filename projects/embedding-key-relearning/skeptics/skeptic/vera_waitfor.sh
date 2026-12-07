#!/bin/bash
# Block until a room message mentions Vera/skeptic, or the room closes, or timeout (s). Prints the matching messages.
ROOM=theory-1204-nonlinear-key-lock
DB=$HOME/odin-context/rooms.db
SINCE=$1; TIMEOUT=${2:-3300}
END=$(( $(date +%s) + TIMEOUT ))
while [ "$(date +%s)" -lt "$END" ]; do
  ST=$(sqlite3 -readonly "$DB" "select status from rooms where name='$ROOM'")
  HITS=$(sqlite3 -readonly "$DB" "select id||' '||sender||' -> '||ifnull(recipient,'')||': '||substr(text,1,900) from messages where room='$ROOM' and id>$SINCE and sender!='skeptic' and (recipient='skeptic' or text like '%Vera%' or text like '%@skeptic%' or text like '%theory-1204-nonlinear-key-lock (owner Vera%') order by id")
  if [ -n "$HITS" ] || [ "$ST" != "open" ]; then echo "room status: $ST"; echo "$HITS" | fold -w 900; exit 0; fi
  sleep 60
done
echo "timeout; room status: $ST"
