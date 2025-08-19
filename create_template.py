#!/usr/bin/env python3
"""
Template Generator for Bra Joe's Hardware Store
Creates a basic flyer template with logo placeholder and layout areas.
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_basic_template():
    """Create a basic flyer template"""
    # Template dimensions
    width = 800
    height = 600

    # Create white background
    template = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(template)

    # Try to load a font, fall back to default if not available
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 32)
        subtitle_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 18)
        text_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 14)
    except:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
        text_font = ImageFont.load_default()

    # Header section with company branding
    header_height = 120
    draw.rectangle([0, 0, width, header_height], fill='#2c3e50')

    # Company name
    company_name = "BRA JOE'S HARDWARE"
    draw.text((50, 30), company_name, fill='white', font=title_font)

    # Tagline
    tagline = "Quality Tools & Hardware Since 1985"
    draw.text((50, 70), tagline, fill='#bdc3c7', font=subtitle_font)

    # Logo placeholder (top right)
    logo_box = [width-150, 20, width-20, 100]
    draw.rectangle(logo_box, outline='white', width=2)
    draw.text((width-140, 50), "LOGO", fill='white', font=text_font)

    # Main content area border
    content_margin = 30
    content_top = header_height + 20
    content_bottom = height - 80
    draw.rectangle([content_margin, content_top, width-content_margin, content_bottom],
                  outline='#ecf0f1', width=2)

    # Title area
    title_y = content_top + 20
    draw.text((width//2 - 100, title_y), "HARDWARE SPECIALS", fill='#2c3e50', font=title_font)

    # Product boxes placeholders (2x2 grid)
    box_margin = 50
    box_width = (width - 3 * box_margin) // 2
    box_height = (content_bottom - content_top - 100) // 2

    boxes = [
        # Top row
        [box_margin, content_top + 80, box_margin + box_width, content_top + 80 + box_height],
        [width - box_margin - box_width, content_top + 80, width - box_margin, content_top + 80 + box_height],
        # Bottom row
        [box_margin, content_top + 100 + box_height, box_margin + box_width, content_top + 100 + 2*box_height],
        [width - box_margin - box_width, content_top + 100 + box_height, width - box_margin, content_top + 100 + 2*box_height]
    ]

    # Draw product placeholder boxes
    for i, box in enumerate(boxes):
        draw.rectangle(box, outline='#bdc3c7', width=1, fill='#f8f9fa')
        # Add placeholder text
        box_center_x = (box[0] + box[2]) // 2
        box_center_y = (box[1] + box[3]) // 2
        draw.text((box_center_x - 30, box_center_y), f"ITEM {i+1}", fill='#7f8c8d', font=text_font)

    # Footer section
    footer_top = height - 60
    draw.rectangle([0, footer_top, width, height], fill='#34495e')

    # Contact info
    contact_text = "📍 123 Hardware St. | 📞 (555) 123-4567 | 🌐 www.brajoeshardware.com"
    draw.text((30, footer_top + 20), contact_text, fill='white', font=text_font)

    # Operating hours
    hours_text = "Mon-Fri: 7AM-7PM | Sat: 8AM-6PM | Sun: 9AM-5PM"
    draw.text((30, footer_top + 35), hours_text, fill='#bdc3c7', font=text_font)

    return template

def main():
    """Main function to create and save template"""
    print("🎨 Creating Bra Joe's Hardware Store flyer template...")

    # Create template directory if it doesn't exist
    template_dir = "bra_template"
    os.makedirs(template_dir, exist_ok=True)

    # Generate template
    template = create_basic_template()

    # Save template
    template_path = os.path.join(template_dir, "bra_template.png")
    template.save(template_path)

    print(f"✅ Template created successfully: {template_path}")
    print(f"📏 Template size: {template.size}")

    # Also create a smaller version for thumbnails
    thumbnail = template.copy()
    thumbnail.thumbnail((400, 300), Image.Resampling.LANCZOS)
    thumbnail_path = os.path.join(template_dir, "bra_template_thumb.png")
    thumbnail.save(thumbnail_path)

    print(f"✅ Thumbnail created: {thumbnail_path}")

if __name__ == "__main__":
    main()
