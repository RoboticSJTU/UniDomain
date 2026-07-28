(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 robot drawer block4 block6 block7 block2 table block5 block8 block1
       )
       (:init
			(on block1 block4)
			(on block3 block1)
			(in_drawer block8 drawer)
			(on block5 block3)
			(on block6 block2)
			(clear block6)
			(on block7 block5)
			(on block2 block7)
			(table table)
			(drawer drawer)
			(hand_free robot)
			(on_table block4 table)
       )
       (:goal
			(and (on block2 block1) (on block3 block2) (on block4 block3) (on block5 block4) (on block6 block5) (on block7 block6) (on block8 block7) (on_table block1 table) (clear block8))       )
)
