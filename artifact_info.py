from __future__ import annotations

from typing import Any

ARTIFACT_DB: dict[str, dict[str, Any]] = {
    "Abu Simbel Temple": {
        "code": "Abu Simbel Temple",
        "name_en": "The Great Temple of Ramesses II (Abu Simbel)",
        "era": "New Kingdom — 19th Dynasty (c. 1264 BCE)",
        "origin": "Abu Simbel, Lower Nubia (Aswan, Egypt)",
        "material": "Rock-Cut Nubian Sandstone",
        "usage": "Royal mortuary & solar alignment temple dedicated to Amun-Ra, Ra-Horakhty, Ptah, and deified Ramesses II",
        "description": (
            "Carved directly into a sandstone mountainside during the reign of Ramesses II, "
            "the facade features four colossal 20-meter seated statues of the pharaoh flanking the entrance."
        ),
        "features": ["Four seated colossi", "Rock-cut facade", "Solar sanctuary alignment", "Nubian sandstone"],
    },
    "Akhenaten": {
        "code": "Akhenaten",
        "name_en": "Colossal Statue of Pharaoh Akhenaten",
        "era": "New Kingdom — 18th Dynasty, Amarna Period (c. 1353–1336 BCE)",
        "origin": "Temple of Aten, East Karnak (Luxor, Egypt)",
        "material": "Carved Sandstone with Painted Traces",
        "usage": "Royal cult statue embodying the revolutionary Amarna artistic style",
        "description": (
            "Distinguished by radical Amarna stylization—elongated face, narrow almond eyes, full lips, "
            "long chin, and expressive proportions—holding the royal crook and flail."
        ),
        "features": ["Elongated facial profile", "Amarna art style", "Crook & flail iconography", "Double crown / Nemes"],
    },
    "Amenhotep III": {
        "code": "Amenhotep III",
        "name_en": "Royal Statue of Pharaoh Amenhotep III",
        "era": "New Kingdom — 18th Dynasty (c. 1390–1352 BCE)",
        "origin": "Thebes / Kom el-Hettan (Luxor, Egypt)",
        "material": "Red Granite / Quartzite / Granodiorite",
        "usage": "Royal temple statuary celebrating prosperity and divine kingship",
        "description": (
            "Characterized by serene, idealized royal features with wide almond-shaped eyes, "
            "broad arched eyebrows, full symmetrical lips, and polished hard-stone craftsmanship."
        ),
        "features": ["Polished hard stone", "Idealized almond eyes", "Royal Nemes / Khepresh", "18th Dynasty realism"],
    },
    "Bent Pyramid": {
        "code": "Bent Pyramid",
        "name_en": "Bent Pyramid of King Sneferu",
        "era": "Old Kingdom — 4th Dynasty (c. 2600 BCE)",
        "origin": "Dahshur Necropolis (Giza, Egypt)",
        "material": "Local Limestone Core & Tura Limestone Casing",
        "usage": "Royal burial monument marking the structural transition to true smooth-sided pyramids",
        "description": (
            "Unique for its abrupt slope change from 54 degrees in the lower section to 43 degrees near the top, "
            "retaining much of its original polished Tura limestone outer casing."
        ),
        "features": ["54° to 43° slope bend", "Intact outer limestone casing", "Dual-angle silhouette", "4th Dynasty masonry"],
    },
    "Colossi of Memnon": {
        "code": "Colossi of Memnon",
        "name_en": "Colossi of Memnon (Amenhotep III)",
        "era": "New Kingdom — 18th Dynasty (c. 1350 BCE)",
        "origin": "Theban Necropolis, West Bank of Luxor, Egypt",
        "material": "Monolithic Quartzite Sandstone",
        "usage": "Twin monumental guardian statues fronting the Mortuary Temple of Amenhotep III",
        "description": (
            "Two 18-meter seated monoliths depicting Pharaoh Amenhotep III facing the rising sun, "
            "flanked by smaller carved figures of Queen Tiye and his mother Mutemwiya."
        ),
        "features": ["Twin seated monoliths", "Weathered quartzite surface", "18-meter monumental scale", "Side relief panels"],
    },
    "Goddess Isis": {
        "code": "Goddess Isis",
        "name_en": "Sculpture & Iconography of Goddess Isis",
        "era": "New Kingdom to Ptolemaic Period (c. 1550–30 BCE)",
        "origin": "Upper & Lower Egypt (Philae / Thebes / Saqqara)",
        "material": "Carved Stone, Cast Bronze, or Gilded Wood",
        "usage": "Votive and temple cult figure representing protection, healing, and royal motherhood",
        "description": (
            "Depicts the goddess Isis identified by her throne hieroglyph headdress or solar disk flanked by cow horns, "
            "often shown seated, winged, or nursing the infant Horus."
        ),
        "features": ["Throne / solar-horn crown", "Protective iconography", "Ankh & papyrus scepter", "Cult statuary form"],
    },
    "Great Sphinx": {
        "code": "Great Sphinx",
        "name_en": "Great Sphinx of Giza",
        "era": "Old Kingdom — 4th Dynasty (c. 2558–2532 BCE)",
        "origin": "Giza Plateau, Egypt",
        "material": "Monolithic Bedrock Limestone",
        "usage": "Royal solar guardian monument associated with Pharaoh Khafre",
        "description": (
            "The largest monolithic statue in the ancient world, carved directly from the Giza limestone bedrock "
            "with the body of a recumbent lion and a royal human head wearing the Nemes headdress."
        ),
        "features": ["Recumbent lion body", "Nemes royal headdress", "Stratified bedrock limestone", "Monolithic carving"],
    },
    "Hatshepsut": {
        "code": "Hatshepsut",
        "name_en": "Royal Portrait of Queen Pharaoh Hatshepsut",
        "era": "New Kingdom — 18th Dynasty (c. 1479–1458 BCE)",
        "origin": "Deir el-Bahari (Luxor, Egypt)",
        "material": "Indurated Limestone / Red Granite",
        "usage": "Royal cult sculpture blending feminine facial refinement with traditional pharaonic regalia",
        "description": (
            "Portrays Egypt's foremost female pharaoh with delicate, poised facial contours, subtle smile, "
            "and traditional kingship symbols including the Nemes headcloth and ceremonial uraeus."
        ),
        "features": ["Refined oval face", "Nemes & uraeus regalia", "Painted limestone traces", "Balanced 18th Dynasty symmetry"],
    },
    "Khafre Pyramid": {
        "code": "Khafre Pyramid",
        "name_en": "Pyramid of Pharaoh Khafre",
        "era": "Old Kingdom — 4th Dynasty (c. 2570 BCE)",
        "origin": "Giza Plateau, Egypt",
        "material": "Limestone Blocks & Red Granite Lower Courses",
        "usage": "Royal tomb complex connected via causeway to the Valley Temple and Great Sphinx",
        "description": (
            "The second-largest pyramid at Giza, immediately recognizable by the smooth white Tura limestone "
            "casing stones still preserved cap-like around its apex."
        ),
        "features": ["Preserved apex casing cap", "53° steep incline", "Elevated bedrock base", "Giza plateau profile"],
    },
    "King Djoser Statue": {
        "code": "King Djoser Statue",
        "name_en": "Seated Limestone Statue of King Djoser",
        "era": "Old Kingdom — 3rd Dynasty (c. 2650 BCE)",
        "origin": "Serdab Chamber, Step Pyramid Complex, Saqqara",
        "material": "Painted Fine Limestone",
        "usage": "Life-sized Ka statue sealed inside the serdab to receive funerary offerings",
        "description": (
            "The oldest known life-sized royal stone statue in Egypt, showing King Djoser wrapped in a tight Heb-Sed "
            "jubilee cloak with heavy tripartite wig, Nemes cloth, and deep inlaid eye sockets."
        ),
        "features": ["Heb-Sed jubilee cloak", "Deep hollowed eye sockets", "Heavy tripartite wig", "Oldest life-size royal statue"],
    },
    "Kom Ombo Temple": {
        "code": "Kom Ombo Temple",
        "name_en": "Double Temple of Kom Ombo",
        "era": "Ptolemaic & Roman Periods (180 BCE – 217 CE)",
        "origin": "Kom Ombo, Aswan Governorate, Egypt",
        "material": "Carved Local Sandstone",
        "usage": "Symmetrical dual temple dedicated simultaneously to Sobek (crocodile god) and Haroeris (Horus the Elder)",
        "description": (
            "Built on a high Nile promontory with perfectly mirrored twin axes, twin sanctuaries, "
            "papyriform hypostyle columns, and famous carved reliefs of ancient medical instruments."
        ),
        "features": ["Dual symmetrical axes", "Papyriform columns", "Ptolemaic sunken reliefs", "Nile promontory setting"],
    },
    "Mask of Tutankhamun": {
        "code": "Mask of Tutankhamun",
        "name_en": "Funerary Golden Mask of Pharaoh Tutankhamun",
        "era": "New Kingdom — 18th Dynasty (c. 1323 BCE)",
        "origin": "Tomb KV62, Valley of the Kings (Luxor, Egypt)",
        "material": "Solid Gold inlaid with Lapis Lazuli, Quartz, Obsidian & Turquoise",
        "usage": "Royal funerary death mask protecting the mummified king for the afterlife",
        "description": (
            "An 11-kilogram masterpiece of ancient goldsmithing featuring striped blue glass and gold Nemes, "
            "vulture (Nekhbet) and cobra (Wadjet) brow insignia, braided beard, and polychrome broad collar."
        ),
        "features": ["Burnished solid gold", "Lapis & glass Nemes stripes", "Nekhbet & Wadjet brow", "Inlaid broad wesekh collar"],
    },
    "Menkaure Pyramid": {
        "code": "Menkaure Pyramid",
        "name_en": "Pyramid of Pharaoh Menkaure",
        "era": "Old Kingdom — 4th Dynasty (c. 2510 BCE)",
        "origin": "Giza Plateau, Egypt",
        "material": "Limestone Core & Aswan Red Granite Lower Casing",
        "usage": "Royal funerary monument accompanied by three smaller Queens' Pyramids",
        "description": (
            "The smallest of the three main Giza pyramids, notable for its lower 16 courses encased in "
            "rough-dressed Aswan red granite and a prominent vertical breach on its north face."
        ),
        "features": ["Red granite lower casing", "Northern face breach", "Three adjacent Queens' Pyramids", "Compact Giza profile"],
    },
    "Nefertiti": {
        "code": "Nefertiti",
        "name_en": "Painted Bust of Queen Nefertiti",
        "era": "New Kingdom — 18th Dynasty, Amarna Period (c. 1345 BCE)",
        "origin": "Workshop of Sculptor Thutmose, Tell el-Amarna, Egypt",
        "material": "Limestone Core coated with Painted Stucco",
        "usage": "Master sculptor's studio model portraying the Great Royal Wife of Akhenaten",
        "description": (
            "Renowned for its graceful elongated neck, finely balanced bone structure, vibrant mineral pigments, "
            "inlaid rock-crystal right eye, and iconic flat-topped blue crown adorned with a colorful diadem."
        ),
        "features": ["Tall flat-topped blue crown", "Polychrome stucco finish", "Graceful elongated neck", "Single inlaid crystal eye"],
    },
    "Philae Temple": {
        "code": "Philae Temple",
        "name_en": "Temple Complex of Isis at Philae",
        "era": "Late Period to Greco-Roman Era (c. 380 BCE – 300 CE)",
        "origin": "Agilkia Island (Relocated from Philae Island), Aswan, Egypt",
        "material": "Carved Nubian Sandstone",
        "usage": "Last active cult center of Goddess Isis and ancient Egyptian hieroglyphic worship",
        "description": (
            "An island sanctuary famed for its towering carved pylons, colonnaded forecourt, "
            "Trajan's Kiosk with floral capitals, and UNESCO-led stone-by-stone relocation above Lake Nasser."
        ),
        "features": ["Island colonnade & pylons", "Trajan's Kiosk capitals", "Isis cult reliefs", "Nile island panorama"],
    },
    "Pottery Dr18": {
        "code": "Pottery Dr18",
        "name_en": "Roman Terra Sigillata Dish — Dragendorff Form 18",
        "era": "Early to Mid Roman Imperial (c. 40–100 CE)",
        "origin": "South Gaul (La Graufesenque) & Mediterranean Trade",
        "material": "Fine Red-Slipped Terracotta (Terra Sigillata)",
        "usage": "Shallow dining platter for everyday and banquet table service",
        "description": (
            "A classic plain-ware Roman platter featuring a low curved wall, subtly beaded lip, "
            "slight internal floor rise, and sturdy circular foot-ring."
        ),
        "features": ["Low curved wall profile", "Glossy red-ochre slip", "Beaded rim & foot-ring", "Wheel-thrown ceramic"],
    },
    "Pottery Dr27": {
        "code": "Pottery Dr27",
        "name_en": "Roman Terra Sigillata Double-Curved Cup — Dragendorff Form 27",
        "era": "Early to Mid Roman Imperial (c. 15–160 CE)",
        "origin": "Gaulish Workshops (South & Central Gaul)",
        "material": "Fine Red-Slipped Terracotta (Terra Sigillata)",
        "usage": "Personal drinking cup or condiment vessel for sauces and wine",
        "description": (
            "Instantly recognizable by its distinctive double-convex (bi-curved) wall profile with a central "
            "constriction, narrow foot-ring, and glossy coral-red slip."
        ),
        "features": ["Double-curved wall profile", "Central waist constriction", "Compact drinking cup form", "Fine coral-red glaze"],
    },
    "Pottery Dr29": {
        "code": "Pottery Dr29",
        "name_en": "Decorated Carinated Bowl — Dragendorff Form 29",
        "era": "Early Roman Imperial (c. 15–85 CE)",
        "origin": "South Gaul (La Graufesenque & Montans)",
        "material": "Mould-Decorated Red-Slipped Terracotta",
        "usage": "Prestige serving bowl with stamped vegetal, scroll, and geometric relief zones",
        "description": (
            "A richly mould-decorated carinated bowl divided into two horizontal ornamental friezes "
            "separated by a beaded central cordon beneath a rouletted, everted rim."
        ),
        "features": ["Carinated dual-zone body", "Mould-pressed relief friezes", "Rouletted everted rim", "Central beaded cordon"],
    },
    "Pyramid of Djoser": {
        "code": "Pyramid of Djoser",
        "name_en": "Step Pyramid of King Djoser",
        "era": "Old Kingdom — 3rd Dynasty (c. 2670 BCE)",
        "origin": "Saqqara Necropolis, Egypt",
        "material": "Cut Local Limestone",
        "usage": "World's earliest colossal cut-stone monument, designed by royal architect Imhotep",
        "description": (
            "Constructed from six stacked rectangular mastaba tiers rising 62 meters high, "
            "revolutionizing Egyptian funerary architecture from mudbrick tombs to monumental stone."
        ),
        "features": ["Six stepped mastaba tiers", "Designed by Imhotep", "Earliest stone pyramid", "Saqqara limestone masonry"],
    },
    "Ramesses II": {
        "code": "Ramesses II",
        "name_en": "Colossal Statue of Pharaoh Ramesses II",
        "era": "New Kingdom — 19th Dynasty (c. 1279–1213 BCE)",
        "origin": "Memphis (Mit Rahina) / Luxor / Tanis, Egypt",
        "material": "Pink Aswan Granite or Fine White Limestone",
        "usage": "Monumental royal propaganda and temple guardian statuary",
        "description": (
            "Depicts Egypt's most prolific builder with a confident aquiline nose, serene faint smile, "
            "broad shoulders, royal cartouches inscribed on shoulders and belt, and Double Crown or Nemes."
        ),
        "features": ["Aquiline royal nose", "Inscribed shoulder cartouches", "Double Crown / Nemes", "Colossal granite carving"],
    },
    "Ramesseum": {
        "code": "Ramesseum",
        "name_en": "The Ramesseum (Mortuary Temple of Ramesses II)",
        "era": "New Kingdom — 19th Dynasty (c. 1258 BCE)",
        "origin": "Theban Necropolis, West Bank of Luxor, Egypt",
        "material": "Carved Sandstone, Granite Colossi & Mudbrick Granaries",
        "usage": "Royal memorial temple honoring Ramesses II and chronicling the Battle of Kadesh",
        "description": (
            "Iconic for its towering Osiride pillars, hypostyle hall columns, fallen colossal granite fragments "
            "of Ramesses II (inspiration for Shelley's Ozymandias), and vaulted mudbrick storerooms."
        ),
        "features": ["Osiride pillar court", "Fallen granite colossus", "Hypostyle sandstone columns", "Battle of Kadesh reliefs"],
    },
    "Temple of Hatshepsut": {
        "code": "Temple of Hatshepsut",
        "name_en": "Mortuary Temple of Hatshepsut (Djeser-Djeseru)",
        "era": "New Kingdom — 18th Dynasty (c. 1470 BCE)",
        "origin": "Deir el-Bahari, West Bank of Luxor, Egypt",
        "material": "Carved White Limestone set against Theban Cliff",
        "usage": "Royal mortuary sanctuary designed by Senenmut honoring Amun-Ra and Hatshepsut",
        "description": (
            "A harmonious three-tiered terraced colonnade rising via broad central ramps directly against "
            "the sheer vertical limestone cliffs of Deir el-Bahari."
        ),
        "features": ["Three terraced colonnades", "Central monumental ramps", "Vertical cliff backdrop", "Punt expedition reliefs"],
    },
    "Thutmose III": {
        "code": "Thutmose III",
        "name_en": "Royal Statue of Pharaoh Thutmose III",
        "era": "New Kingdom — 18th Dynasty (c. 1479–1425 BCE)",
        "origin": "Karnak Temple Cachette (Luxor, Egypt)",
        "material": "Polished Greywacke / Basalt / Granodiorite",
        "usage": "Votive royal statuary of the warrior pharaoh who expanded Egypt's empire to its zenith",
        "description": (
            "Exquisitely polished dark-stone sculpture featuring a distinctive aquiline nose, youthful athletic "
            "physique, calm smile, pleated shendyt kilt, and tall White Crown of Upper Egypt."
        ),
        "features": ["Polished greywacke stone", "Tall White Crown (Hedjet)", "Distinctive aquiline nose", "Athletic striding stance"],
    },
    "Tutankhamun & Ankhesenamun": {
        "code": "Tutankhamun & Ankhesenamun",
        "name_en": "Statue & Reliefs of Tutankhamun with Queen Ankhesenamun",
        "era": "New Kingdom — Late 18th Dynasty (c. 1332–1323 BCE)",
        "origin": "Thebes / Valley of the Kings (Luxor, Egypt)",
        "material": "Carved Limestone, Alabaster, or Gilded Wood",
        "usage": "Royal dyad sculpture and ceremonial scenes celebrating marital devotion and divine legitimacy",
        "description": (
            "Intimate post-Amarna royal depiction capturing the young king Tutankhamun alongside Queen "
            "Ankhesenamun with tender gestures, flowing pleated garments, and lingering Amarna grace."
        ),
        "features": ["Royal couple dyad", "Post-Amarna naturalistic style", "Pleated ceremonial robes", "Intimate affectionate pose"],
    },
}


def get_artifact_info(code: str) -> dict[str, Any]:
    if code in ARTIFACT_DB:
        return ARTIFACT_DB[code]
    return {
        "code": code,
        "name_en": code,
        "era": "Ancient Heritage Collection",
        "origin": "Archaeological Archive",
        "material": "Stone / Ceramic / Carved Artifact",
        "usage": "Cataloged archaeological specimen",
        "description": f"Recognized artifact class ({code}) from the ARCHA deep learning heritage archive.",
        "features": ["Visual form match", "Surface texture signature", "Structural silhouette"],
    }