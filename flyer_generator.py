#!/usr/bin/env python3
"""
Flyer Generator using LangChain for Bra Joe's Hardware Store
This module handles the creation of hardware flyers using templates and AI-generated content.
"""

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import pytesseract
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from datetime import datetime
import uuid

@dataclass
class HardwareItem:
    """Represents a hardware item with its properties"""
    name: str
    category: str
    description: str
    confidence: str
    source_image: str
    estimated_price: Optional[str] = None
    features: Optional[List[str]] = None

@dataclass
class FlyerLayout:
    """Represents the layout configuration for a flyer"""
    num_items: int
    template_path: str
    item_boxes: List[Dict[str, int]]  # [{'x': x, 'y': y, 'width': w, 'height': h}]
    logo_position: Dict[str, int]
    title_position: Dict[str, int]

class FlyerGenerator:
    """Main class for generating hardware store flyers"""

    def __init__(self, api_key: str, template_dir: str = "bra_template", samples_dir: str = "samples"):
        """
        Initialize the flyer generator

        Args:
            api_key: OpenAI API key
            template_dir: Directory containing flyer templates
            samples_dir: Directory containing sample flyers for context
        """
        self.api_key = api_key
        self.template_dir = template_dir
        self.samples_dir = samples_dir
        self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        self.llm = OpenAI(openai_api_key=api_key, temperature=0.3)

        # Initialize vector database
        self.vector_store = None
        self._setup_vector_database()

        # Predefined layouts for different item counts
        self.layouts = self._define_layouts()

        # Check if we have a blank template for dynamic layout
        self.blank_template_path = os.path.join(template_dir, "bra_template_empty.png")
        self.use_dynamic_layout = os.path.exists(self.blank_template_path)
        if self.use_dynamic_layout:
            print("✅ Found blank template - dynamic layout enabled")

    def _setup_vector_database(self):
        """Setup vector database with sample flyers for context"""
        print("📚 Setting up vector database...")

        documents = []

        # Load sample flyers if they exist
        if os.path.exists(self.samples_dir):
            for filename in os.listdir(self.samples_dir):
                if filename.endswith('.pdf'):
                    file_path = os.path.join(self.samples_dir, filename)
                    try:
                        loader = PyPDFLoader(file_path)
                        pages = loader.load()
                        documents.extend(pages)
                        print(f"✅ Loaded sample: {filename}")
                    except Exception as e:
                        print(f"❌ Error loading {filename}: {e}")

        # Add template information and flyer best practices
        template_context = """
        Bra Joe's Hardware Store Flyer Template Guidelines:

        Company: Bra Joe's Hardware Store
        Style: Professional, clean, hardware store aesthetic

        Typical flyer elements:
        - Company logo prominently displayed
        - Clear product images in organized grid
        - Product names and brief descriptions
        - Competitive pricing
        - Contact information
        - Professional color scheme (blues, grays, whites)

        Product presentation:
        - High-quality product images
        - Clear, readable product names
        - Brief but informative descriptions
        - Emphasis on quality and value
        - Organized in easy-to-scan layout

        Target audience: DIY enthusiasts, contractors, homeowners
        Tone: Professional, trustworthy, value-focused
        """

        if documents or template_context:
            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            if documents:
                texts = text_splitter.split_documents(documents)
            else:
                texts = []

            # Add template context
            from langchain_core.documents import Document
            template_doc = Document(page_content=template_context, metadata={'source': 'template_guidelines'})
            texts.append(template_doc)

            # Create vector store
            self.vector_store = FAISS.from_documents(texts, self.embeddings)
            print(f"✅ Vector database created with {len(texts)} chunks")
        else:
            print("⚠️ No sample documents found, creating basic context")
            from langchain_core.documents import Document
            basic_doc = Document(page_content=template_context, metadata={'source': 'basic_guidelines'})
            self.vector_store = FAISS.from_documents([basic_doc], self.embeddings)

    def _define_layouts(self) -> Dict[int, FlyerLayout]:
        """Define layouts for different numbers of items"""
        layouts = {}

        # Layout for 1 item - center large
        layouts[1] = FlyerLayout(
            num_items=1,
            template_path=os.path.join(self.template_dir, "bra_template.png"),
            item_boxes=[{'x': 200, 'y': 250, 'width': 400, 'height': 300}],
            logo_position={'x': 50, 'y': 50},
            title_position={'x': 200, 'y': 150}
        )

        # Layout for 2 items - side by side
        layouts[2] = FlyerLayout(
            num_items=2,
            template_path=os.path.join(self.template_dir, "bra_template.png"),
            item_boxes=[
                {'x': 100, 'y': 250, 'width': 300, 'height': 250},
                {'x': 450, 'y': 250, 'width': 300, 'height': 250}
            ],
            logo_position={'x': 50, 'y': 50},
            title_position={'x': 200, 'y': 150}
        )

        # Layout for 3 items - triangle arrangement
        layouts[3] = FlyerLayout(
            num_items=3,
            template_path=os.path.join(self.template_dir, "bra_template.png"),
            item_boxes=[
                {'x': 300, 'y': 200, 'width': 250, 'height': 200},
                {'x': 100, 'y': 450, 'width': 250, 'height': 200},
                {'x': 500, 'y': 450, 'width': 250, 'height': 200}
            ],
            logo_position={'x': 50, 'y': 50},
            title_position={'x': 300, 'y': 150}
        )

        # Layout for 4 items - 2x2 grid
        layouts[4] = FlyerLayout(
            num_items=4,
            template_path=os.path.join(self.template_dir, "bra_template.png"),
            item_boxes=[
                {'x': 100, 'y': 200, 'width': 250, 'height': 200},
                {'x': 400, 'y': 200, 'width': 250, 'height': 200},
                {'x': 100, 'y': 450, 'width': 250, 'height': 200},
                {'x': 400, 'y': 450, 'width': 250, 'height': 200}
            ],
            logo_position={'x': 50, 'y': 50},
            title_position={'x': 300, 'y': 150}
        )

        return layouts

    def create_dynamic_layout(self, num_items: int, template_path: str) -> Dict[str, Any]:
        """
        Create a dynamic layout based on number of items and template size

        Args:
            num_items: Number of items to place
            template_path: Path to blank template

        Returns:
            Layout configuration with calculated positions
        """
        try:
            # Load template to get dimensions
            template_img = Image.open(template_path)
            template_width, template_height = template_img.size

            print(f"🎨 Creating dynamic layout for {num_items} items on {template_width}x{template_height} template")

            # Define layout areas (avoiding header/footer)
            header_height = int(template_height * 0.15)  # 15% for header
            footer_height = int(template_height * 0.12)  # 12% for footer
            content_height = template_height - header_height - footer_height

            margin = 40
            usable_width = template_width - (2 * margin)
            usable_height = content_height - (2 * margin)

            # Calculate QR position (top right corner of header)
            qr_size = min(80, header_height - 20)
            qr_boxes = [{
                'x': template_width - qr_size - 20,
                'y': 10,
                'width': qr_size,
                'height': qr_size,
                'type': 'qr'
            }]

            # Calculate optimal grid layout for items
            if num_items == 1:
                # Single large item in center
                item_width = min(400, usable_width)
                item_height = min(300, usable_height)
                item_boxes = [{
                    'x': margin + (usable_width - item_width) // 2,
                    'y': header_height + margin + (usable_height - item_height) // 2,
                    'width': item_width,
                    'height': item_height,
                    'type': 'item'
                }]

            elif num_items == 2:
                # Two items side by side
                item_width = (usable_width - 30) // 2  # 30px gap between items
                item_height = min(280, usable_height)
                y_pos = header_height + margin + (usable_height - item_height) // 2

                item_boxes = [
                    {
                        'x': margin,
                        'y': y_pos,
                        'width': item_width,
                        'height': item_height,
                        'type': 'item'
                    },
                    {
                        'x': margin + item_width + 30,
                        'y': y_pos,
                        'width': item_width,
                        'height': item_height,
                        'type': 'item'
                    }
                ]

            elif num_items == 3:
                # Triangle layout: 1 on top, 2 on bottom
                item_width = min(250, (usable_width - 30) // 2)
                item_height = min(200, (usable_height - 40) // 2)

                # Top item (centered)
                top_x = margin + (usable_width - item_width) // 2

                item_boxes = [
                    {
                        'x': top_x,
                        'y': header_height + margin,
                        'width': item_width,
                        'height': item_height,
                        'type': 'item'
                    },
                    {
                        'x': margin + (usable_width - 2 * item_width - 30) // 2,
                        'y': header_height + margin + item_height + 40,
                        'width': item_width,
                        'height': item_height,
                        'type': 'item'
                    },
                    {
                        'x': margin + (usable_width - 2 * item_width - 30) // 2 + item_width + 30,
                        'y': header_height + margin + item_height + 40,
                        'width': item_width,
                        'height': item_height,
                        'type': 'item'
                    }
                ]

            else:  # 4 or more items
                # 2x2 grid (or more rows if needed)
                cols = 2 if num_items <= 4 else 3
                rows = (num_items + cols - 1) // cols  # Ceiling division

                item_width = (usable_width - (cols - 1) * 30) // cols
                item_height = (usable_height - (rows - 1) * 30) // rows

                # Ensure reasonable minimum sizes
                item_width = max(item_width, 150)
                item_height = max(item_height, 120)

                item_boxes = []
                for i in range(num_items):
                    row = i // cols
                    col = i % cols

                    x = margin + col * (item_width + 30)
                    y = header_height + margin + row * (item_height + 30)

                    item_boxes.append({
                        'x': x,
                        'y': y,
                        'width': item_width,
                        'height': item_height,
                        'type': 'item'
                    })

            # Calculate title position
            title_position = {
                'x': margin,
                'y': header_height // 3,
                'width': template_width - margin * 2 - qr_size - 40
            }

            layout = {
                'num_items': num_items,
                'template_path': template_path,
                'item_boxes': item_boxes,
                'qr_boxes': qr_boxes,
                'title_position': title_position,
                'template_size': (template_width, template_height),
                'dynamic': True
            }

            print(f"✅ Created dynamic layout with {len(item_boxes)} item positions and {len(qr_boxes)} QR position")
            return layout

        except Exception as e:
            print(f"❌ Error creating dynamic layout: {e}")
            return None

    def generate_flyer_content(self, items: List[HardwareItem]) -> Dict[str, Any]:
        """
        Generate marketing content for flyer items using LangChain

        Args:
            items: List of hardware items to include in flyer

        Returns:
            Dictionary containing generated content and metadata
        """
        print(f"🎨 Generating flyer content for {len(items)} items...")

        # Create prompt template
        prompt_template = """
        You are a marketing expert for Bra Joe's Hardware Store. Create compelling flyer content for the following hardware items.

        Context from previous flyers:
        {context}

        Hardware Items:
        {items_info}

        Please provide:
        1. A catchy flyer title (max 8 words)
        2. For each item, provide:
           - Enhanced product name (concise but appealing)
           - Marketing description (1-2 sentences highlighting benefits)
           - Estimated competitive price range
           - Key selling points (2-3 bullet points)

        Format as JSON with this structure:
        {{
            "title": "Flyer title here",
            "items": [
                {{
                    "name": "Enhanced product name",
                    "description": "Marketing description",
                    "price_range": "$X.XX - $XX.XX",
                    "selling_points": ["Point 1", "Point 2", "Point 3"]
                }}
            ]
        }}

        Focus on value, quality, and practical benefits. Keep the tone professional but approachable.
        """

        # Format items information
        items_info = []
        for item in items:
            item_text = f"- {item.name} ({item.category}): {item.description}"
            items_info.append(item_text)

        items_str = "\n".join(items_info)

        # Get context from vector store
        context = ""
        if self.vector_store:
            try:
                retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
                qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",
                    retriever=retriever
                )

                # Query for relevant context
                context_query = f"hardware store flyer marketing for: {', '.join([item.name for item in items])}"
                context = qa_chain.run(context_query)
            except Exception as e:
                print(f"⚠️ Error retrieving context: {e}")
                context = "Create professional hardware store marketing content focusing on quality and value."

        # Create the prompt
        prompt = PromptTemplate(
            input_variables=["context", "items_info"],
            template=prompt_template
        )

        # Generate content
        try:
            response = self.llm(prompt.format(context=context, items_info=items_str))

            # Parse JSON response
            try:
                content = json.loads(response)
            except json.JSONDecodeError:
                # Fallback if JSON parsing fails
                print("⚠️ JSON parsing failed, creating fallback content")
                content = self._create_fallback_content(items)

            return content

        except Exception as e:
            print(f"❌ Error generating content: {e}")
            return self._create_fallback_content(items)

    def _create_fallback_content(self, items: List[HardwareItem]) -> Dict[str, Any]:
        """Create fallback content if AI generation fails"""
        return {
            "title": "Quality Hardware at Great Prices",
            "items": [
                {
                    "name": item.name,
                    "description": item.description or f"Quality {item.category.lower()} for your projects",
                    "price_range": "Competitive Pricing",
                    "selling_points": ["High Quality", "Great Value", "Professional Grade"]
                }
                for item in items
            ]
        }

    def detect_boxes(self, template_path: str) -> Dict[str, List[Dict[str, int]]]:
        """
        Detect white ITEM boxes and QR boxes in the template image using computer vision

        Args:
            template_path: Path to template image

        Returns:
            Dictionary with 'item_boxes' and 'qr_boxes' lists
        """
        print("🔍 Detecting ITEM and QR boxes in template...")

        try:
            # Load template image
            template_img = cv2.imread(template_path)
            if template_img is None:
                print(f"❌ Could not load template: {template_path}")
                return {'item_boxes': [], 'qr_boxes': []}

            # Convert to grayscale
            gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)

            # Create mask for white areas (boxes should be white or very light)
            # Adjust threshold as needed - looking for very light areas
            _, white_mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            item_boxes = []
            qr_boxes = []
            min_area = 3000  # Minimum area for a box to be considered

            for contour in contours:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h

                # Filter boxes by size
                if area > min_area and w > 40 and h > 40:
                    # Get the region of interest for OCR
                    roi = gray[y:y+h, x:x+w]

                    try:
                        # Use OCR to detect text content
                        text = pytesseract.image_to_string(roi, config='--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789').strip().upper()
                        print(f"📝 OCR detected text in box at ({x},{y}): '{text}'")

                        # Check if text contains "QR"
                        if "QR" in text:
                            qr_boxes.append({
                                'x': x,
                                'y': y,
                                'width': w,
                                'height': h,
                                'area': area,
                                'type': 'qr',
                                'text': text
                            })
                            print(f"🔲 Found QR box with text '{text}': x={x}, y={y}, w={w}, h={h}")
                        elif "ITEM" in text or len(text) > 0:
                            # If it has ITEM text or any other text, it's an ITEM box
                            item_boxes.append({
                                'x': x,
                                'y': y,
                                'width': w,
                                'height': h,
                                'area': area,
                                'type': 'item',
                                'text': text
                            })
                            print(f"📦 Found ITEM box with text '{text}': x={x}, y={y}, w={w}, h={h}")
                        else:
                            # Fallback to heuristics if no text detected
                            aspect_ratio = w / h
                            template_height = template_img.shape[0]

                            if (0.7 < aspect_ratio < 1.4 and y < template_height * 0.4):
                                qr_boxes.append({
                                    'x': x,
                                    'y': y,
                                    'width': w,
                                    'height': h,
                                    'area': area,
                                    'type': 'qr',
                                    'text': text
                                })
                                print(f"🔲 Found QR box (heuristic): x={x}, y={y}, w={w}, h={h}")
                            else:
                                item_boxes.append({
                                    'x': x,
                                    'y': y,
                                    'width': w,
                                    'height': h,
                                    'area': area,
                                    'type': 'item',
                                    'text': text
                                })
                                print(f"📦 Found ITEM box (heuristic): x={x}, y={y}, w={w}, h={h}")

                    except Exception as e:
                        print(f"⚠️ OCR failed for box at ({x},{y}): {e}")
                        # Fallback to heuristics if OCR completely fails
                        aspect_ratio = w / h
                        template_height = template_img.shape[0]

                        if (0.7 < aspect_ratio < 1.4 and y < template_height * 0.4):
                            qr_boxes.append({
                                'x': x,
                                'y': y,
                                'width': w,
                                'height': h,
                                'area': area,
                                'type': 'qr'
                            })
                            print(f"🔲 Found QR box (fallback): x={x}, y={y}, w={w}, h={h}")
                        else:
                            item_boxes.append({
                                'x': x,
                                'y': y,
                                'width': w,
                                'height': h,
                                'area': area,
                                'type': 'item'
                            })
                            print(f"📦 Found ITEM box (fallback): x={x}, y={y}, w={w}, h={h}")

            # Sort boxes by position (top-to-bottom, left-to-right)
            item_boxes.sort(key=lambda box: (box['y'], box['x']))
            qr_boxes.sort(key=lambda box: (box['y'], box['x']))

            print(f"✅ Detected {len(item_boxes)} ITEM boxes and {len(qr_boxes)} QR boxes")
            return {'item_boxes': item_boxes, 'qr_boxes': qr_boxes}

        except Exception as e:
            print(f"❌ Error detecting boxes: {e}")
            return {'item_boxes': [], 'qr_boxes': []}

    def debug_save_detected_boxes(self, template_path: str, boxes_dict: Dict[str, List[Dict[str, int]]],
                                 debug_path: str = "debug_detected_boxes.png"):
        """
        Save a debug image showing detected boxes for visualization

        Args:
            template_path: Path to template image
            boxes_dict: Dictionary with 'item_boxes' and 'qr_boxes'
            debug_path: Path to save debug image
        """
        try:
            template_img = Image.open(template_path)
            debug_img = template_img.copy()
            draw = ImageDraw.Draw(debug_img)

            # Draw rectangles around detected ITEM boxes in red
            for i, box in enumerate(boxes_dict.get('item_boxes', [])):
                draw.rectangle([box['x'], box['y'],
                              box['x'] + box['width'],
                              box['y'] + box['height']],
                             outline='red', width=3)
                draw.text((box['x'] + 5, box['y'] + 5), f"ITEM {i+1}",
                         fill='red', font=ImageFont.load_default())

            # Draw rectangles around detected QR boxes in blue
            for i, box in enumerate(boxes_dict.get('qr_boxes', [])):
                draw.rectangle([box['x'], box['y'],
                              box['x'] + box['width'],
                              box['y'] + box['height']],
                             outline='blue', width=3)
                draw.text((box['x'] + 5, box['y'] + 5), f"QR {i+1}",
                         fill='blue', font=ImageFont.load_default())

            debug_img.save(debug_path)
            print(f"🐛 Debug image saved: {debug_path}")

        except Exception as e:
            print(f"❌ Error saving debug image: {e}")

    def create_flyer_image(self, items: List[HardwareItem], content: Dict[str, Any],
                          uploaded_images: Dict[str, str]) -> str:
        """
        Create the actual flyer image by combining template with items

        Args:
            items: List of hardware items
            content: Generated marketing content
            uploaded_images: Dict mapping filename to file path

        Returns:
            Path to generated flyer image
        """
        print(f"🖼️ Creating flyer image...")

        # Determine which template to use
        num_items = len(items)

        # Check if we should use dynamic layout with blank template
        if self.use_dynamic_layout and num_items > 0:
            template_path = self.blank_template_path
            layout = self.create_dynamic_layout(num_items, template_path)
            print(f"🎨 Using dynamic layout with blank template")
        else:
            # Use pre-defined template with box detection
            template_path = os.path.join(self.template_dir, "bra_template.png")
            layout = None
            print(f"📐 Using pre-defined template with box detection")

        # Load template
        try:
            if os.path.exists(template_path):
                template_img = Image.open(template_path)
                print(f"✅ Loaded template: {template_path}")
            else:
                # Create a basic template if none exists
                print("⚠️ Template not found, creating basic template")
                template_img = Image.new('RGB', (800, 600), color='white')
                template_path = None

            flyer_img = template_img.copy()
            draw = ImageDraw.Draw(flyer_img)

            # Try to load a font
            try:
                title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
                item_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 16)
                small_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
            except:
                try:
                    # Try alternative font paths
                    title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
                    item_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
                    small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
                except:
                    title_font = ImageFont.load_default()
                    item_font = ImageFont.load_default()
                    small_font = ImageFont.load_default()

            # Determine layout strategy
            if layout and layout.get('dynamic'):
                # Use dynamic layout
                item_boxes = layout['item_boxes']
                qr_boxes = layout['qr_boxes']
                title_position = layout['title_position']
                print(f"🎨 Using dynamic layout: {len(item_boxes)} item boxes, {len(qr_boxes)} QR boxes")
            else:
                # Use box detection for pre-defined template
                detected_boxes_dict = {'item_boxes': [], 'qr_boxes': []}
                if template_path:
                    detected_boxes_dict = self.detect_boxes(template_path)

                # Use detected boxes or fall back to predefined layouts
                detected_item_boxes = detected_boxes_dict.get('item_boxes', [])
                detected_qr_boxes = detected_boxes_dict.get('qr_boxes', [])

                if detected_item_boxes:
                    item_boxes = detected_item_boxes[:len(items)]
                    print(f"📦 Using {len(item_boxes)} detected ITEM boxes for {len(items)} items")
                else:
                    # Fall back to predefined layout
                    if num_items in self.layouts:
                        fallback_layout = self.layouts[num_items]
                    else:
                        fallback_layout = self.layouts[4]
                    item_boxes = fallback_layout.item_boxes[:len(items)]
                    print(f"📦 Using predefined layout for {len(items)} items")

                # Handle QR boxes
                if detected_qr_boxes:
                    qr_boxes = detected_qr_boxes
                    print(f"🔲 Found {len(qr_boxes)} QR boxes to fill")
                else:
                    qr_boxes = []
                    print("⚠️ No QR boxes detected")

                # Default title position for non-dynamic layouts
                title_position = {'x': 200, 'y': 150}

            # Add title to flyer
            title = content.get('title', 'Hardware Store Specials')
            if layout and layout.get('dynamic'):
                # Use calculated title position and size for dynamic layout
                title_x = title_position['x']
                title_y = title_position['y']
                # Wrap title if needed for dynamic layout
                if len(title) * 12 > title_position.get('width', 400):  # Rough character width estimate
                    words = title.split()
                    if len(words) > 1:
                        mid = len(words) // 2
                        title = ' '.join(words[:mid]) + '\n' + ' '.join(words[mid:])
            else:
                # Use fixed position for detected box layouts
                template_width, template_height = template_img.size
                title_x = template_width // 2 - len(title) * 6
                title_y = title_position['y']

            draw.text((title_x, title_y), title, fill='#2c3e50', font=title_font)

            # Fill boxes with item images
            for i, (item, box) in enumerate(zip(items, item_boxes)):
                # Find the corresponding uploaded image
                item_image_path = None
                for filename, filepath in uploaded_images.items():
                    if filename == item.source_image:
                        item_image_path = filepath
                        break

                if item_image_path and os.path.exists(item_image_path):
                    try:
                        # Load item image
                        item_img = Image.open(item_image_path)

                        # Calculate dimensions - leave space for text at bottom
                        image_height = int(box['height'] * 0.7)
                        text_height = box['height'] - image_height

                        # Resize item image to fit in the box (maintaining aspect ratio)
                        item_img.thumbnail((box['width'], image_height), Image.Resampling.LANCZOS)

                        # Center the image in the box
                        img_width, img_height = item_img.size
                        x_offset = (box['width'] - img_width) // 2
                        y_offset = (image_height - img_height) // 2

                        paste_x = box['x'] + x_offset
                        paste_y = box['y'] + y_offset

                        # Create white background for the box first
                        white_bg = Image.new('RGB', (box['width'], box['height']), 'white')
                        flyer_img.paste(white_bg, (box['x'], box['y']))

                        # Paste item image
                        flyer_img.paste(item_img, (paste_x, paste_y))

                        # Add item text below image
                        text_y = box['y'] + image_height + 5
                        item_content = content['items'][i] if i < len(content['items']) else {}
                        item_name = item_content.get('name', item.name)

                        # Wrap text if too long
                        if len(item_name) > 20:
                            item_name = item_name[:17] + "..."

                        # Draw item name
                        text_bbox = draw.textbbox((0, 0), item_name, font=item_font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_x = box['x'] + (box['width'] - text_width) // 2  # Center text

                        draw.text((text_x, text_y), item_name, fill='black', font=item_font)

                        # Draw price if available
                        price = item_content.get('price_range', '')
                        if price and text_y + 35 < box['y'] + box['height']:
                            price_bbox = draw.textbbox((0, 0), price, font=small_font)
                            price_width = price_bbox[2] - price_bbox[0]
                            price_x = box['x'] + (box['width'] - price_width) // 2
                            draw.text((price_x, text_y + 18), price, fill='#0066cc', font=small_font)

                        print(f"✅ Filled box with {item.name}")

                    except Exception as e:
                        print(f"❌ Error processing image for {item.name}: {e}")
                        # Fill with placeholder
                        draw.rectangle([box['x'], box['y'], box['x'] + box['width'], box['y'] + box['height']],
                                     outline='gray', fill='lightgray')
                        draw.text((box['x'] + 10, box['y'] + 10), item.name, fill='black', font=item_font)

            # Fill QR boxes with QR code image
            qr_image_path = os.path.join(self.template_dir, "QR.png")
            if qr_boxes and os.path.exists(qr_image_path):
                try:
                    qr_img = Image.open(qr_image_path)
                    print(f"✅ Loaded QR image: {qr_image_path}")

                    for i, qr_box in enumerate(qr_boxes):
                        # For dynamic layouts, draw background box first
                        if layout and layout.get('dynamic'):
                            # Draw a subtle border for the QR area
                            draw.rectangle([qr_box['x']-2, qr_box['y']-2,
                                          qr_box['x'] + qr_box['width']+2,
                                          qr_box['y'] + qr_box['height']+2],
                                         outline='#cccccc', fill='white', width=1)

                        # Resize QR image to fit the box
                        qr_resized = qr_img.copy()
                        qr_resized.thumbnail((qr_box['width'], qr_box['height']), Image.Resampling.LANCZOS)

                        # Center the QR code in the box
                        qr_width, qr_height = qr_resized.size
                        x_offset = (qr_box['width'] - qr_width) // 2
                        y_offset = (qr_box['height'] - qr_height) // 2

                        paste_x = qr_box['x'] + x_offset
                        paste_y = qr_box['y'] + y_offset

                        # Paste QR code
                        flyer_img.paste(qr_resized, (paste_x, paste_y))
                        print(f"✅ Filled QR box {i+1}")

                except Exception as e:
                    print(f"❌ Error processing QR image: {e}")
                    # Fill QR boxes with placeholder
                    for qr_box in qr_boxes:
                        draw.rectangle([qr_box['x'], qr_box['y'],
                                      qr_box['x'] + qr_box['width'],
                                      qr_box['y'] + qr_box['height']],
                                     outline='blue', fill='lightblue')
                        draw.text((qr_box['x'] + 10, qr_box['y'] + 10), "QR CODE",
                                 fill='black', font=small_font)
            elif qr_boxes:
                print(f"⚠️ QR image not found at {qr_image_path}, using placeholder")
                # Fill QR boxes with placeholder
                for qr_box in qr_boxes:
                    draw.rectangle([qr_box['x'], qr_box['y'],
                                  qr_box['x'] + qr_box['width'],
                                  qr_box['y'] + qr_box['height']],
                                 outline='blue', fill='lightblue')
                    draw.text((qr_box['x'] + 10, qr_box['y'] + 10), "QR CODE",
                             fill='black', font=small_font)
                else:
                    print(f"⚠️ No image found for {item.name}, using placeholder")
                    # Fill with placeholder
                    draw.rectangle([box['x'], box['y'], box['x'] + box['width'], box['y'] + box['height']],
                                 outline='gray', fill='lightgray')
                    draw.text((box['x'] + 10, box['y'] + 10), item.name, fill='black', font=item_font)

            # Save generated flyer
            output_filename = f"flyer_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.png"
            output_path = os.path.join("generated_flyers", output_filename)

            # Create output directory if it doesn't exist
            os.makedirs("generated_flyers", exist_ok=True)

            flyer_img.save(output_path)
            print(f"✅ Flyer saved to: {output_path}")

            return output_path

        except Exception as e:
            print(f"❌ Error creating flyer image: {e}")
            raise

    def generate_complete_flyer(self, items: List[HardwareItem],
                              uploaded_images: Dict[str, str],
                              debug: bool = False) -> Dict[str, Any]:
        """
        Generate a complete flyer with content and image

        Args:
            items: List of hardware items
            uploaded_images: Dict mapping filename to file path
            debug: Whether to save debug images showing detected boxes

        Returns:
            Dictionary containing flyer data and file path
        """
        print(f"🚀 Generating complete flyer for {len(items)} items...")

        try:
            # Generate marketing content
            content = self.generate_flyer_content(items)

            # Optionally create debug image showing detected boxes
            if debug:
                template_path = os.path.join(self.template_dir, "bra_template.png")
                if os.path.exists(template_path):
                    detected_boxes_dict = self.detect_boxes(template_path)
                    if detected_boxes_dict['item_boxes'] or detected_boxes_dict['qr_boxes']:
                        self.debug_save_detected_boxes(template_path, detected_boxes_dict)

            # Create flyer image
            flyer_path = self.create_flyer_image(items, content, uploaded_images)

            # Return complete flyer data
            result = {
                'success': True,
                'flyer_path': flyer_path,
                'content': content,
                'items_count': len(items),
                'generated_at': datetime.now().isoformat(),
                'template_used': os.path.join(self.template_dir, "bra_template.png"),
                'debug_enabled': debug
            }

            print("✅ Flyer generation completed successfully!")
            return result

        except Exception as e:
            print(f"❌ Error in flyer generation: {e}")
            return {
                'success': False,
                'error': str(e),
                'items_count': len(items)
            }

# Utility functions for integration with main app

def convert_identification_to_items(identification_data: Dict[str, Any]) -> List[HardwareItem]:
    """Convert identification results to HardwareItem objects"""
    items = []

    if 'all_items' in identification_data:
        for item_data in identification_data['all_items']:
            item = HardwareItem(
                name=item_data.get('name', 'Unknown Item'),
                category=item_data.get('category', 'hardware'),
                description=item_data.get('description', 'Quality hardware item'),
                confidence=item_data.get('confidence', 'medium'),
                source_image=item_data.get('source_image', ''),
            )
            items.append(item)

    return items

def create_image_mapping(uploaded_files: List[Dict[str, str]]) -> Dict[str, str]:
    """Create mapping from stored filename to file path"""
    mapping = {}
    for file_info in uploaded_files:
        stored_name = file_info.get('stored_name', '')
        file_path = file_info.get('file_path', '')
        if stored_name and file_path:
            mapping[stored_name] = file_path

    return mapping
