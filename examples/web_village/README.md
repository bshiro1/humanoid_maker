# A small third-person game in the browser

People of Humanoid Maker in a village at evening: you are Kira, a sellsword. A smith hammers, an old woman sits on a bench, a farm hand looks for his goat, an orc keeps the gate, an elf collects songs.

1. **Start**: `./.venv/Scripts/python.exe -m http.server -d examples/web_village` in the folder of the program (any plain web server will do), then open `http://localhost:8000`.
2. **Keys**: WASD or arrows walk, Shift run, Alt stroll, Space jump, E talk and sit, F sword, R put it away, Q wave; mouse and wheel move the camera.
3. **Code**: `game.js` (150 lines: people, keys, camera, talks), `village.js` (houses, trees, light and tools, all built in code), `humanoid.js` and `vendor` are copies of `engines/web`.
4. **People**: tiers 3 and 4 in one file each, 5.9 to 7.1 MB for a .glb, 49 MB for the whole folder. Measured in Edge on an RTX 5080, 1280 x 720, without a display limit: about 480 pictures a second, 390 while other programs kept the processor busy (95 draw calls, 310,000 triangles).
5. **Change them**: they stand as text in `cast/characters`. With `HM_HOME` set to `examples/web_village/cast`: `./humanoid.bat make "Kira Falk" --set hair.color=black`, then
   `./humanoid.bat export "Kira Falk" --engine three --tiers 3 4 --opt max_texture=1024 --opt face_texture=2048 --opt quality=86 --animations idle_woman walk jog sprint jump_start jump_air jump_land wave sit_down sit_idle sit_stand_up sword_idle sword_slash sword_combo talk_1 -o examples/web_village/people/Kira_Falk`. The others need only the clips named in `roles` at the top of `game.js`.
6. **Who made what**: some clothes and movements are under CC-BY; the names for the credits stand in `people/*/*.CREDITS.txt`. three.js: MIT, `vendor/LICENSE-three.txt`. Everything else belongs to Humanoid Maker, same licence.
