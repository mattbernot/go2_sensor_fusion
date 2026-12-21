# Vpliv fuzije vizualnih in globinskih podatkov na zaznavo objektov in navigacijo štirinožnega robota

Projekt povezuje kamero RGB-D z gibanjem štirinožnega robota Unitree Go2. Model YOLO zazna izbrani predmet, iz globinske slike oceni njegovo oddaljenost in prek SDK-ja Unitree pošlje ukaze za približevanje. Izbirno globinsko preverjanje robotu pomaga ločiti prostorski predmet od ravninske upodobitve. Repozitorij vsebuje aplikacijo za robota, kalibracijske meritve globine ter ločena preizkusa kakovosti zaznavanja na Windows in zmogljivosti na Linux Jetson Orin Nano.

## Namestitev na Jetson

```bash
git clone https://github.com/mattbernot/go2_sensor_fusion.git
cd go2_sensor_fusion
bash install_go2.sh
```

## Primer

"potted plant" okvir - 2D ali 3D predmet, kamera se osvežuje neprestano.

![2Dbox](./images/gifs/plant_2D_box.gif)

"potted plant" maska -  2D ali 3D predmet, kamera se osveži na zaznavo.

![2Dmask](./images/gifs/plant_2D_mask.gif)

"potted plant" --3d - robot sledi izbranemu predmetu le, če je ta 3D.

![3Dmask](./images/gifs/plant_3D_mask.gif)
